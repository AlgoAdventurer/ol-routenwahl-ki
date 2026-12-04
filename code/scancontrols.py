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


def _parse_svg_coord(raw: str | None) -> float:
    if not raw or not raw.strip():
        return 0.0
    m = _NUM_RE.search(raw)
    if not m:
        raise ValueError(f"Ungültige SVG-Koordinate: {raw!r}")
    return float(m.group(0))


def _text_coords(te: ET.Element) -> tuple[float, float]:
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
    return (_parse_svg_coord(raw_x), _parse_svg_coord(raw_y))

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
            ns = root.tag[1:root.tag.find("}")] if root.tag.startswith("{") else ""
            text_tag = f"{{{ns}}}text" if ns else "text"
            for te in root.findall(f".//{text_tag}"):
                if id(te) in hidden_nodes:
                    continue
                txt = "".join(te.itertext()).strip()
                try:
                    lbl = int(txt)
                    x, y = _text_coords(te)
                    number_positions.append((lbl, x, y))
                except (ValueError, IndexError):
                    continue
            number_positions.sort(key=lambda t: t[0])
            break

    def bbox_center(d_attr: str):
        nums = [float(n) for n in _NUM_RE.findall(d_attr)]
        xs, ys = nums[0::2], nums[1::2]
        if not xs or not ys:
            return (0.0, 0.0)
        return ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)

    def element_center(elem: ET.Element, path_tag: str, ns: str) -> tuple[float, float]:
        p = elem if elem.tag == path_tag else elem.find(f".//{path_tag}")
        if p is not None and p.get("d"):
            return bbox_center(p.get("d", ""))
        circle_tag = f"{{{ns}}}circle" if ns else "circle"
        ellipse_tag = f"{{{ns}}}ellipse" if ns else "ellipse"
        for shape_tag in (circle_tag, ellipse_tag):
            sh = elem if elem.tag == shape_tag else elem.find(f".//{shape_tag}")
            if sh is not None and sh.get("cx") is not None and sh.get("cy") is not None:
                try:
                    return (_parse_svg_coord(sh.get("cx")), _parse_svg_coord(sh.get("cy")))
                except ValueError:
                    pass
        rect_tag = f"{{{ns}}}rect" if ns else "rect"
        rc = elem if elem.tag == rect_tag else elem.find(f".//{rect_tag}")
        if rc is not None and rc.get("x") is not None and rc.get("y") is not None:
            try:
                rx = _parse_svg_coord(rc.get("x"))
                ry = _parse_svg_coord(rc.get("y"))
                rw = _parse_svg_coord(rc.get("width"))
                rh = _parse_svg_coord(rc.get("height"))
                return (rx + rw / 2, ry + rh / 2)
            except ValueError:
                pass
        return (0.0, 0.0)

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
                objs = [
                    c for c in list(stroke)
                    if id(c) not in hidden_nodes and c.tag in (path_tag, circle_tag, ellipse_tag, rect_tag)
                ]
            if not objs:
                continue
            # Zentren berechnen
            centers = [element_center(o, path_tag, ns) for o in objs]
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
            # Einzelauszug speichern
            for iobj in order:
                control_counter += 1
                new_svg = ET.Element(root.tag, root.attrib.copy())
                for d in defs:
                    new_svg.append(copy.deepcopy(d))
                new_g = ET.Element(stroke.tag, stroke.attrib.copy())
                new_g.append(copy.deepcopy(objs[iobj]))
                new_svg.append(new_g)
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