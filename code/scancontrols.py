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


def _parse_safe_svg(svg_path: str) -> ET.Element:
    content = Path(svg_path).read_text(encoding="utf-8")
    if DOCTYPE_ENTITY_RE.search(content):
        raise ValueError(f"SVG enthält unzulässige DOCTYPE/ENTITY-Deklarationen: {svg_path}")
    return ET.fromstring(content)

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
                prefer.sort(reverse=True)
                chosen = prefer[0][1] if prefer else candidates[0]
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
            ns = root.tag[1:root.tag.find("}")] if root.tag.startswith("{") else ""
            text_tag = f"{{{ns}}}text" if ns else "text"
            for te in root.findall(f".//{text_tag}"):
                txt = (te.text or "").strip()
                try:
                    lbl = int(txt)
                    x = float(te.get("x", 0))
                    y = float(te.get("y", 0))
                    number_positions.append((lbl, x, y))
                except ValueError:
                    continue
            number_positions.sort(key=lambda t: t[0])
            break

    def bbox_center(d_attr: str):
        nums = [float(n) for n in re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", d_attr)]
        xs, ys = nums[0::2], nums[1::2]
        if not xs or not ys:
            return (0.0, 0.0)
        return ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)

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
            ns = root.tag[1:root.tag.find("}")] if root.tag.startswith("{") else ""
            g_tag = f"{{{ns}}}g" if ns else "g"
            path_tag = f"{{{ns}}}path" if ns else "path"
            defs = [copy.deepcopy(e) for e in root if e.tag.endswith("defs")]
            top = root.find(g_tag)
            if top is None:
                continue
            stroke = next((c for c in top.findall(g_tag) if "stroke" in c.attrib), None)
            if stroke is None:
                continue
            objs = stroke.findall(g_tag)
            # Zentren berechnen
            centers = []
            for o in objs:
                p = o.find(f".//{path_tag}")
                centers.append(bbox_center(p.get("d", "")) if p is not None else (0, 0))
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