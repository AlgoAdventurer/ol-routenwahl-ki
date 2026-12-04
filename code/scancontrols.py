# scancontrols.py

import os
import shutil
import tomllib
import xml.etree.ElementTree as ET
import copy
import re
import math
from pathlib import Path

DOCTYPE_ENTITY_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
IMPORTANT_RE = re.compile(r"\s*!important\s*$", re.IGNORECASE)
ZERO_ALPHA_COLOR_RE = re.compile(
    r"^(?:rgba|hsla)\s*\([^,]+,[^,]+,[^,]+,\s*(0+(?:\.0+)?%?)\s*\)$",
    re.IGNORECASE,
)


def _parse_safe_svg(svg_path: str) -> ET.Element:
    content = Path(svg_path).read_text(encoding="utf-8-sig")
    if DOCTYPE_ENTITY_RE.search(content):
        raise ValueError(f"SVG enthält unzulässige DOCTYPE/ENTITY-Deklarationen: {svg_path}")
    return ET.fromstring(content)


NON_RENDERABLE_CONTAINERS = {"defs", "clippath", "mask", "pattern", "symbol", "metadata", "style"}


def _clean_css_value(val: str) -> str:
    cleaned = CSS_COMMENT_RE.sub("", val).strip()
    return IMPORTANT_RE.sub("", cleaned).strip().lower()


def _parse_style_map(style: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    cleaned_style = CSS_COMMENT_RE.sub("", style)
    for decl in cleaned_style.split(";"):
        if ":" not in decl:
            continue
        k, v = decl.split(":", 1)
        key = k.strip().lower()
        if key:
            parsed[key] = _clean_css_value(v)
    return parsed


def _is_zero_opacity(val: str) -> bool:
    cleaned = val.strip().lower()
    if not cleaned:
        return False
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1].strip()
    try:
        num = float(cleaned)
    except ValueError:
        return False
    return math.isfinite(num) and num <= 0.0


def _collect_hidden_or_non_renderable(root: ET.Element) -> set[int]:
    skipped: set[int] = set()

    def walk(elem: ET.Element, subtree_hidden: bool, inherited_visibility: str) -> None:
        tag = elem.tag.split("}")[-1].lower()
        style = _parse_style_map(elem.get("style", ""))
        display = style.get("display", elem.get("display", "").strip().lower())
        opacity = style.get("opacity", elem.get("opacity", "").strip().lower())
        vis_own = style.get("visibility", elem.get("visibility", "").strip().lower())
        vis = vis_own or inherited_visibility

        permanently_hidden = (
            subtree_hidden
            or tag in NON_RENDERABLE_CONTAINERS
            or display == "none"
            or _is_zero_opacity(opacity)
        )
        if permanently_hidden or vis in ("hidden", "collapse"):
            skipped.add(id(elem))
        for child in elem:
            walk(child, permanently_hidden, vis)

    walk(root, False, "")
    return skipped


def _has_active_stroke(elem: ET.Element) -> bool:
    style = _parse_style_map(elem.get("style", ""))
    stroke_opacity = style.get("stroke-opacity", _clean_css_value(elem.get("stroke-opacity", "")))
    if _is_zero_opacity(stroke_opacity):
        return False
    stroke_val = style["stroke"] if "stroke" in style else _clean_css_value(elem.get("stroke", ""))
    if not stroke_val or stroke_val in ("none", "transparent") or ZERO_ALPHA_COLOR_RE.match(stroke_val):
        return False
    return True


_NUM_RE = re.compile(r"[-+]?(?:\d+\.\d+|\d+|\.\d+)(?:[eE][-+]?\d+)?")
_TRANSFORM_OP_RE = re.compile(r"([a-zA-Z]+)\s*\(([^)]*)\)")
_PATH_WS_COMMA_RE = re.compile(r"[\s,]*")
_IDENTITY_MATRIX: tuple[float, float, float, float, float, float] = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _mat_mul(
    m1: tuple[float, float, float, float, float, float],
    m2: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _mat_apply(
    m: tuple[float, float, float, float, float, float], x: float, y: float
) -> tuple[float, float]:
    return (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


def _parse_transform(transform_str: str | None) -> tuple[float, float, float, float, float, float]:
    if not transform_str or not transform_str.strip():
        return _IDENTITY_MATRIX
    mat = _IDENTITY_MATRIX
    for match in _TRANSFORM_OP_RE.finditer(transform_str):
        op = match.group(1).strip().lower()
        args = [float(v) for v in _NUM_RE.findall(match.group(2))]
        if not args or not all(math.isfinite(v) for v in args):
            continue
        op_mat: tuple[float, float, float, float, float, float] | None = None
        if op == "matrix" and len(args) >= 6:
            op_mat = (args[0], args[1], args[2], args[3], args[4], args[5])
        elif op == "translate":
            tx = args[0]
            ty = args[1] if len(args) >= 2 else 0.0
            op_mat = (1.0, 0.0, 0.0, 1.0, tx, ty)
        elif op == "scale":
            sx = args[0]
            sy = args[1] if len(args) >= 2 else sx
            op_mat = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        elif op == "rotate":
            rad = math.radians(args[0])
            cos_a = math.cos(rad)
            sin_a = math.sin(rad)
            rot = (cos_a, sin_a, -sin_a, cos_a, 0.0, 0.0)
            if len(args) >= 3:
                cx, cy = args[1], args[2]
                op_mat = _mat_mul(_mat_mul((1.0, 0.0, 0.0, 1.0, cx, cy), rot), (1.0, 0.0, 0.0, 1.0, -cx, -cy))
            else:
                op_mat = rot
        elif op == "skewx":
            op_mat = (1.0, 0.0, math.tan(math.radians(args[0])), 1.0, 0.0, 0.0)
        elif op == "skewy":
            op_mat = (1.0, math.tan(math.radians(args[0])), 0.0, 1.0, 0.0, 0.0)
        if op_mat is not None:
            mat = _mat_mul(mat, op_mat)
    return mat


def _collect_tree_metadata(
    root: ET.Element,
) -> tuple[dict[int, tuple[float, float, float, float, float, float]], dict[int, ET.Element]]:
    matrices: dict[int, tuple[float, float, float, float, float, float]] = {}
    parents: dict[int, ET.Element] = {}

    def walk(elem: ET.Element, parent_mat: tuple[float, float, float, float, float, float]) -> None:
        cur_mat = _mat_mul(parent_mat, _parse_transform(elem.get("transform")))
        matrices[id(elem)] = cur_mat
        for child in elem:
            parents[id(child)] = elem
            walk(child, cur_mat)

    walk(root, _IDENTITY_MATRIX)
    return matrices, parents


def _cubic_extrema_t(p0: float, p1: float, p2: float, p3: float) -> list[float]:
    a = -p0 + 3.0 * p1 - 3.0 * p2 + p3
    b = 2.0 * (p0 - 2.0 * p1 + p2)
    c = p1 - p0
    roots: list[float] = []
    if abs(a) < 1e-12:
        if abs(b) > 1e-12:
            t = -c / b
            if 0.0 < t < 1.0:
                roots.append(t)
        return roots
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return roots
    sq = math.sqrt(disc)
    for t in ((-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)):
        if 0.0 < t < 1.0:
            roots.append(t)
    return roots


def _eval_cubic(p0: float, p1: float, p2: float, p3: float, t: float) -> float:
    mt = 1.0 - t
    return mt * mt * mt * p0 + 3.0 * mt * mt * t * p1 + 3.0 * mt * t * t * p2 + t * t * t * p3


def _eval_quad(p0: float, p1: float, p2: float, t: float) -> float:
    mt = 1.0 - t
    return mt * mt * p0 + 2.0 * mt * t * p1 + t * t * p2


def _sample_svg_arc(
    x1: float,
    y1: float,
    rx: float,
    ry: float,
    phi_deg: float,
    large_arc: int,
    sweep: int,
    x2: float,
    y2: float,
) -> list[tuple[float, float]]:
    if (x1 == x2 and y1 == y2) or rx == 0.0 or ry == 0.0:
        return [(x2, y2)]
    rx = abs(rx)
    ry = abs(ry)
    phi = math.radians(phi_deg % 360.0)
    cos_p = math.cos(phi)
    sin_p = math.sin(phi)

    dx2 = (x1 - x2) / 2.0
    dy2 = (y1 - y2) / 2.0
    x1p = cos_p * dx2 + sin_p * dy2
    y1p = -sin_p * dx2 + cos_p * dy2

    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        scale = math.sqrt(lam)
        rx *= scale
        ry *= scale

    num = max(0.0, rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p)
    den = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    if den <= 1e-18:
        return [(x2, y2)]
    coef = math.sqrt(num / den) * (-1.0 if large_arc == sweep else 1.0)
    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)

    cx = cos_p * cxp - sin_p * cyp + (x1 + x2) / 2.0
    cy = sin_p * cxp + cos_p * cyp + (y1 + y2) / 2.0

    def vec_angle(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        nrm = math.hypot(ux, uy) * math.hypot(vx, vy)
        if nrm <= 1e-18:
            return 0.0
        ang = math.acos(max(-1.0, min(1.0, dot / nrm)))
        return -ang if (ux * vy - uy * vx) < 0.0 else ang

    vx1 = (x1p - cxp) / rx
    vy1 = (y1p - cyp) / ry
    vx2 = (-x1p - cxp) / rx
    vy2 = (-y1p - cyp) / ry
    theta1 = vec_angle(1.0, 0.0, vx1, vy1)
    dtheta = vec_angle(vx1, vy1, vx2, vy2)
    if sweep == 0 and dtheta > 0.0:
        dtheta -= 2.0 * math.pi
    elif sweep == 1 and dtheta < 0.0:
        dtheta += 2.0 * math.pi

    steps = max(8, int(math.ceil(abs(dtheta) / (math.pi / 8.0))))
    samples: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        th = theta1 + dtheta * (i / steps)
        ct = math.cos(th)
        st = math.sin(th)
        px = cos_p * rx * ct - sin_p * ry * st + cx
        py = sin_p * rx * ct + cos_p * ry * st + cy
        samples.append((px, py))
    samples.append((x2, y2))
    return samples


def _parse_path_points(
    d_attr: str, matrix: tuple[float, float, float, float, float, float] = _IDENTITY_MATRIX
) -> list[tuple[float, float]]:
    """Parst SVG-Pfaddaten (M/m, L/l, H/h, V/v, C/c, S/s, Q/q, T/t, A/a, Z/z) und wendet `matrix` an."""
    pts: list[tuple[float, float]] = []
    n = len(d_attr)
    pos = 0
    cmd = ""
    last_cmd = ""
    cx = cy = sx = sy = 0.0
    last_ctrl_x = last_ctrl_y = 0.0
    has_started = False

    def skip_sep() -> None:
        nonlocal pos
        m = _PATH_WS_COMMA_RE.match(d_attr, pos)
        if m:
            pos = m.end()

    def read_num() -> float | None:
        nonlocal pos
        skip_sep()
        m = _NUM_RE.match(d_attr, pos)
        if not m:
            return None
        pos = m.end()
        val = float(m.group(0))
        return val if math.isfinite(val) else None

    def read_flag() -> int | None:
        nonlocal pos
        skip_sep()
        if pos < n and d_attr[pos] in ("0", "1"):
            val = 1 if d_attr[pos] == "1" else 0
            pos += 1
            return val
        return None

    while pos < n:
        skip_sep()
        if pos >= n:
            break
        ch = d_attr[pos]
        if ch in "MmZzLlHhVvCcSsQqTtAa":
            cmd = ch
            pos += 1
            if cmd in ("Z", "z"):
                cx, cy = sx, sy
                last_cmd = cmd
                cmd = ""
                continue
        elif not cmd:
            break

        rel = cmd.islower()
        upper = cmd.upper()

        if upper == "M":
            x = read_num()
            y = read_num()
            if x is None or y is None:
                break
            if rel and has_started:
                cx += x
                cy += y
            else:
                cx, cy = x, y
            has_started = True
            sx, sy = cx, cy
            pts.append(_mat_apply(matrix, cx, cy))
            last_cmd = cmd
            cmd = "l" if rel else "L"
        elif upper == "L":
            x = read_num()
            y = read_num()
            if x is None or y is None:
                break
            cx, cy = (cx + x, cy + y) if rel else (x, y)
            pts.append(_mat_apply(matrix, cx, cy))
            last_cmd = cmd
        elif upper == "H":
            x = read_num()
            if x is None:
                break
            cx = cx + x if rel else x
            pts.append(_mat_apply(matrix, cx, cy))
            last_cmd = cmd
        elif upper == "V":
            y = read_num()
            if y is None:
                break
            cy = cy + y if rel else y
            pts.append(_mat_apply(matrix, cx, cy))
            last_cmd = cmd
        elif upper == "C":
            vals = [read_num() for _ in range(6)]
            if any(v is None for v in vals):
                break
            x1, y1, x2, y2, x, y = vals  # type: ignore[misc]
            if rel:
                x1, y1 = cx + x1, cy + y1
                x2, y2 = cx + x2, cy + y2
                x, y = cx + x, cy + y
            p0 = _mat_apply(matrix, cx, cy)
            p1 = _mat_apply(matrix, x1, y1)
            p2 = _mat_apply(matrix, x2, y2)
            p3 = _mat_apply(matrix, x, y)
            pts.append(p0)
            for t in set(_cubic_extrema_t(p0[0], p1[0], p2[0], p3[0]) + _cubic_extrema_t(p0[1], p1[1], p2[1], p3[1]) + [0.5]):
                pts.append((_eval_cubic(p0[0], p1[0], p2[0], p3[0], t), _eval_cubic(p0[1], p1[1], p2[1], p3[1], t)))
            pts.append(p3)
            last_ctrl_x, last_ctrl_y = x2, y2
            cx, cy = x, y
            last_cmd = cmd
        elif upper == "S":
            vals = [read_num() for _ in range(4)]
            if any(v is None for v in vals):
                break
            x2, y2, x, y = vals  # type: ignore[misc]
            if last_cmd in "CcSs":
                x1, y1 = 2.0 * cx - last_ctrl_x, 2.0 * cy - last_ctrl_y
            else:
                x1, y1 = cx, cy
            if rel:
                x2, y2 = cx + x2, cy + y2
                x, y = cx + x, cy + y
            p0 = _mat_apply(matrix, cx, cy)
            p1 = _mat_apply(matrix, x1, y1)
            p2 = _mat_apply(matrix, x2, y2)
            p3 = _mat_apply(matrix, x, y)
            pts.append(p0)
            for t in set(_cubic_extrema_t(p0[0], p1[0], p2[0], p3[0]) + _cubic_extrema_t(p0[1], p1[1], p2[1], p3[1]) + [0.5]):
                pts.append((_eval_cubic(p0[0], p1[0], p2[0], p3[0], t), _eval_cubic(p0[1], p1[1], p2[1], p3[1], t)))
            pts.append(p3)
            last_ctrl_x, last_ctrl_y = x2, y2
            cx, cy = x, y
            last_cmd = cmd
        elif upper == "Q":
            vals = [read_num() for _ in range(4)]
            if any(v is None for v in vals):
                break
            x1, y1, x, y = vals  # type: ignore[misc]
            if rel:
                x1, y1 = cx + x1, cy + y1
                x, y = cx + x, cy + y
            p0 = _mat_apply(matrix, cx, cy)
            p1 = _mat_apply(matrix, x1, y1)
            p2 = _mat_apply(matrix, x, y)
            pts.append(p0)
            for a0, a1, a2 in ((p0[0], p1[0], p2[0]), (p0[1], p1[1], p2[1])):
                denom = a0 - 2.0 * a1 + a2
                if abs(denom) > 1e-12:
                    t = (a0 - a1) / denom
                    if 0.0 < t < 1.0:
                        pts.append((_eval_quad(p0[0], p1[0], p2[0], t), _eval_quad(p0[1], p1[1], p2[1], t)))
            pts.append(p2)
            last_ctrl_x, last_ctrl_y = x1, y1
            cx, cy = x, y
            last_cmd = cmd
        elif upper == "T":
            x = read_num()
            y = read_num()
            if x is None or y is None:
                break
            if last_cmd in "QqTt":
                x1, y1 = 2.0 * cx - last_ctrl_x, 2.0 * cy - last_ctrl_y
            else:
                x1, y1 = cx, cy
            if rel:
                x, y = cx + x, cy + y
            p0 = _mat_apply(matrix, cx, cy)
            p1 = _mat_apply(matrix, x1, y1)
            p2 = _mat_apply(matrix, x, y)
            pts.append(p0)
            for a0, a1, a2 in ((p0[0], p1[0], p2[0]), (p0[1], p1[1], p2[1])):
                denom = a0 - 2.0 * a1 + a2
                if abs(denom) > 1e-12:
                    t = (a0 - a1) / denom
                    if 0.0 < t < 1.0:
                        pts.append((_eval_quad(p0[0], p1[0], p2[0], t), _eval_quad(p0[1], p1[1], p2[1], t)))
            pts.append(p2)
            last_ctrl_x, last_ctrl_y = x1, y1
            cx, cy = x, y
            last_cmd = cmd
        elif upper == "A":
            rx = read_num()
            ry = read_num()
            rot = read_num()
            fa = read_flag()
            fs = read_flag()
            x = read_num()
            y = read_num()
            if None in (rx, ry, rot, fa, fs, x, y):
                break
            nx, ny = (cx + x, cy + y) if rel else (x, y)  # type: ignore[operator]
            pts.append(_mat_apply(matrix, cx, cy))
            for sx_pt, sy_pt in _sample_svg_arc(cx, cy, rx, ry, rot, fa, fs, nx, ny):  # type: ignore[arg-type]
                pts.append(_mat_apply(matrix, sx_pt, sy_pt))
            cx, cy = nx, ny
            last_cmd = cmd
        else:
            break

    return pts


def _parse_svg_coord(raw: str | None) -> float:
    if not raw or not raw.strip():
        return 0.0
    m = _NUM_RE.search(raw)
    if not m:
        raise ValueError(f"Ungültige SVG-Koordinate: {raw!r}")
    return float(m.group(0))


def _text_coords(
    te: ET.Element,
    matrix: tuple[float, float, float, float, float, float] = _IDENTITY_MATRIX,
) -> tuple[float, float]:
    raw_x = te.get("x")
    raw_y = te.get("y")
    if raw_x is None or not raw_x.strip() or raw_y is None or not raw_y.strip():
        for child in te.iter():
            if child is te:
                continue
            if (raw_x is None or not raw_x.strip()) and child.get("x") is not None and child.get("x", "").strip():
                raw_x = child.get("x")
            if (raw_y is None or not raw_y.strip()) and child.get("y") is not None and child.get("y", "").strip():
                raw_y = child.get("y")
    return _mat_apply(matrix, _parse_svg_coord(raw_x), _parse_svg_coord(raw_y))

def copy_svgs(temp_dir: str, current_dir: str) -> None:
    # 1) TOML-Datei laden
    filelist_dir = os.path.join(current_dir, "filelist")
    if not os.path.isdir(filelist_dir):
        raise FileNotFoundError(f"Verzeichnis '{filelist_dir}' existiert nicht.")
    toml_path = os.path.join(filelist_dir, "controls.toml")
    if not os.path.isfile(toml_path):
        raise FileNotFoundError(f"'{toml_path}' nicht gefunden.")
    with open(toml_path, "rb") as tf:
        toml_data = tomllib.load(tf)
    files_mapping = toml_data.get("files", {})
    if not isinstance(files_mapping, dict):
        raise KeyError("Erwartetes Format: [files] als dict in controls.toml")

    # 2) Eingabe- und Ausgabe-Verzeichnisse
    input_dir = os.path.join(temp_dir, "output_svgs")
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Input-Verzeichnis '{input_dir}' existiert nicht.")
    controls_dir = os.path.join(temp_dir, "controls")
    os.makedirs(controls_dir, exist_ok=True)

    input_dir_resolved = Path(input_dir).resolve()

    def resolve_input_svg(name: str) -> str | None:
        """Findet eine Datei in input_dir.
        1) Direkter Treffer (nur innerhalb von input_dir)
        2) Fallback: Suche nach erster Zahl wie 701.000 im Namen und gleiche beliebige Datei, die diese Zahl enthält
        """
        direct = (input_dir_resolved / name).resolve()
        if direct.is_relative_to(input_dir_resolved) and direct.is_file():
            return str(direct)
        m = re.search(r"-?\d+\.\d+", name)
        if m:
            token = m.group(0)
            candidates = [f for f in os.listdir(input_dir) if f.lower().endswith('.svg') and token in f]
            if candidates:
                # Bevorzuge Kandidaten, die zusätzlich einen semantischen Teil (start/finish/restart/controls) enthalten
                lowered = name.lower()
                prefer = []
                for f in candidates:
                    score = 0
                    if 'start' in lowered and re.search(r"start|beginn", f.lower()):
                        score += 2
                    if 'finish' in lowered or 'ziel' in lowered:
                        if re.search(r"finish|ziel|end", f.lower()):
                            score += 2
                    if 'restart' in lowered:
                        if 'restart' in f.lower():
                            score += 1
                    if 'control' in lowered or 'posten' in lowered:
                        if re.search(r"control|posten|control", f.lower()):
                            score += 1
                    prefer.append((score, f))
                prefer.sort(key=lambda item: (-item[0], item[1]))
                chosen = prefer[0][1] if prefer else sorted(candidates)[0]
                return os.path.join(input_dir, chosen)
        return None

    # 3) Nummern-Positionen einlesen (einzige "numbers"-Datei)
    number_positions = []
    for name, action in files_mapping.items():
        if isinstance(action, str) and action.strip().lower() == "numbers":
            path = resolve_input_svg(name)
            if not path or not os.path.isfile(path):
                continue
            root = _parse_safe_svg(path)
            hidden_nodes = _collect_hidden_or_non_renderable(root)
            matrices, _ = _collect_tree_metadata(root)
            ns = root.tag[1:root.tag.find("}")] if root.tag.startswith("{") else ""
            text_tag = f"{{{ns}}}text" if ns else "text"
            for te in root.findall(f".//{text_tag}"):
                if id(te) in hidden_nodes:
                    continue
                txt = "".join(te.itertext()).strip()
                try:
                    lbl = int(txt)
                    x, y = _text_coords(te, matrices.get(id(te), _IDENTITY_MATRIX))
                    number_positions.append((lbl, x, y))
                except (ValueError, IndexError):
                    continue
            number_positions.sort(key=lambda t: t[0])
            break

    def bbox_center(
        d_attr: str,
        matrix: tuple[float, float, float, float, float, float] = _IDENTITY_MATRIX,
    ) -> tuple[float, float]:
        pts = _parse_path_points(d_attr, matrix)
        if not pts:
            return (0.0, 0.0)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return ((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0)

    def element_center(
        elem: ET.Element,
        path_tag: str,
        ns: str,
        matrices: dict[int, tuple[float, float, float, float, float, float]],
        hidden_nodes: set[int],
    ) -> tuple[float, float]:
        circle_tag = f"{{{ns}}}circle" if ns else "circle"
        ellipse_tag = f"{{{ns}}}ellipse" if ns else "ellipse"
        rect_tag = f"{{{ns}}}rect" if ns else "rect"
        polygon_tag = f"{{{ns}}}polygon" if ns else "polygon"
        polyline_tag = f"{{{ns}}}polyline" if ns else "polyline"

        all_pts: list[tuple[float, float]] = []
        for node in elem.iter():
            if id(node) in hidden_nodes:
                continue
            mat = matrices.get(id(node), _IDENTITY_MATRIX)
            tag = node.tag
            if tag == path_tag and node.get("d"):
                all_pts.extend(_parse_path_points(node.get("d", ""), mat))
            elif tag in (circle_tag, ellipse_tag):
                try:
                    cx = _parse_svg_coord(node.get("cx"))
                    cy = _parse_svg_coord(node.get("cy"))
                    if tag == circle_tag and node.get("r") is not None:
                        r = abs(_parse_svg_coord(node.get("r")))
                        for dx, dy in ((-r, 0.0), (r, 0.0), (0.0, -r), (0.0, r)):
                            all_pts.append(_mat_apply(mat, cx + dx, cy + dy))
                    elif tag == ellipse_tag and node.get("rx") is not None and node.get("ry") is not None:
                        rx = abs(_parse_svg_coord(node.get("rx")))
                        ry = abs(_parse_svg_coord(node.get("ry")))
                        for dx, dy in ((-rx, 0.0), (rx, 0.0), (0.0, -ry), (0.0, ry)):
                            all_pts.append(_mat_apply(mat, cx + dx, cy + dy))
                    else:
                        all_pts.append(_mat_apply(mat, cx, cy))
                except ValueError:
                    pass
            elif tag == rect_tag and (node.get("width") is not None or node.get("x") is not None):
                try:
                    rx = _parse_svg_coord(node.get("x"))
                    ry = _parse_svg_coord(node.get("y"))
                    rw = _parse_svg_coord(node.get("width"))
                    rh = _parse_svg_coord(node.get("height"))
                    for px, py in ((rx, ry), (rx + rw, ry), (rx + rw, ry + rh), (rx, ry + rh)):
                        all_pts.append(_mat_apply(mat, px, py))
                except ValueError:
                    pass
            elif tag in (polygon_tag, polyline_tag) and node.get("points"):
                nums = [float(v) for v in _NUM_RE.findall(node.get("points", ""))]
                for i in range(0, len(nums) - 1, 2):
                    if math.isfinite(nums[i]) and math.isfinite(nums[i + 1]):
                        all_pts.append(_mat_apply(mat, nums[i], nums[i + 1]))

        if not all_pts:
            return (0.0, 0.0)
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        return ((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0)

    # globaler Zähler fuer controlX-Dateien
    control_counter = 0

    # 4) Dateien verarbeiten
    for name, action in files_mapping.items():
        if not isinstance(action, str):
            continue
        mode = action.strip().lower()
        src = resolve_input_svg(name)

        # Start oder Finish kopieren
        if mode in ("start", "finish"):
            if src and os.path.isfile(src):
                dst = os.path.join(controls_dir, f"{mode}.svg")
                shutil.copy2(src, dst)
            continue

        # Restart kopieren
        if mode == "restart":
            if src and os.path.isfile(src):
                dst = os.path.join(controls_dir, "restart.svg")
                shutil.copy2(src, dst)
            continue

        # Controls aufsplitten
        if mode == "controls":
            if not (src and os.path.isfile(src)):
                continue
            root = _parse_safe_svg(src)
            hidden_nodes = _collect_hidden_or_non_renderable(root)
            matrices, parents = _collect_tree_metadata(root)
            ns = root.tag[1:root.tag.find("}")] if root.tag.startswith("{") else ""
            g_tag = f"{{{ns}}}g" if ns else "g"
            path_tag = f"{{{ns}}}path" if ns else "path"
            defs = [copy.deepcopy(e) for e in root if e.tag.endswith("defs")]
            top = next((c for c in root.findall(g_tag) if id(c) not in hidden_nodes), None)
            if top is None:
                continue
            stroke = next(
                (c for c in top.findall(g_tag) if id(c) not in hidden_nodes and _has_active_stroke(c)),
                None,
            )
            if stroke is None:
                stroke = next(
                    (
                        c for c in top.findall(f".//{g_tag}")
                        if id(c) not in hidden_nodes and _has_active_stroke(c) and len(list(c)) > 0
                    ),
                    None,
                )
            if stroke is None and _has_active_stroke(top):
                stroke = top
            if stroke is None:
                continue
            objs = [c for c in stroke.findall(g_tag) if id(c) not in hidden_nodes]
            if not objs:
                circle_tag = f"{{{ns}}}circle" if ns else "circle"
                ellipse_tag = f"{{{ns}}}ellipse" if ns else "ellipse"
                rect_tag = f"{{{ns}}}rect" if ns else "rect"
                polygon_tag = f"{{{ns}}}polygon" if ns else "polygon"
                polyline_tag = f"{{{ns}}}polyline" if ns else "polyline"
                objs = [
                    c for c in list(stroke)
                    if id(c) not in hidden_nodes
                    and c.tag in (path_tag, circle_tag, ellipse_tag, rect_tag, polygon_tag, polyline_tag)
                ]
            if not objs:
                continue
            # Zentren berechnen (inkl. Pfadbefehle & kumulativer SVG-Transforms)
            centers = [element_center(o, path_tag, ns, matrices, hidden_nodes) for o in objs]
            # Reihenfolge bestimmen
            if number_positions:
                mapping = []
                for i, (gx, gy) in enumerate(centers):
                    lbl, _, _ = min(
                        number_positions,
                        key=lambda t: math.hypot(gx - t[1], gy - t[2])
                    )
                    mapping.append((i, lbl))
                mapping.sort(key=lambda t: t[1])
                order = [i for i, _ in mapping]
            else:
                order = list(range(len(objs)))
            # Vorfahren-Kette (root -> ... -> stroke) sammeln, damit Layer-Transforms erhalten bleiben
            ancestor_chain: list[ET.Element] = []
            cur: ET.Element | None = stroke
            while cur is not None and cur is not root:
                ancestor_chain.append(cur)
                cur = parents.get(id(cur))
            ancestor_chain.reverse()
            # Einzelauszug speichern
            for iobj in order:
                control_counter += 1
                new_svg = ET.Element(root.tag, root.attrib.copy())
                for d in defs:
                    new_svg.append(copy.deepcopy(d))
                parent_out = new_svg
                for anc in ancestor_chain:
                    wrapper = ET.Element(anc.tag, anc.attrib.copy())
                    parent_out.append(wrapper)
                    parent_out = wrapper
                parent_out.append(copy.deepcopy(objs[iobj]))
                if ns:
                    ET.register_namespace("", ns)
                out = os.path.join(controls_dir, f"control{control_counter}.svg")
                ET.ElementTree(new_svg).write(out, encoding="utf-8", xml_declaration=True)
            continue

        # numbers oder unbekannte Aktion: ueberspringen
        continue

def count_controls(temp_dir: str, current_dir: str) -> int:
    copy_svgs(temp_dir, current_dir)
    ctrldir = os.path.join(temp_dir, "controls")
    if not os.path.isdir(ctrldir):
        return 0
    return len([f for f in os.listdir(ctrldir) if f.lower().endswith(".svg")])