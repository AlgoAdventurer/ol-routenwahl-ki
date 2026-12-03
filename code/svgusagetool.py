# svg_combiner.py

import os
import re
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

PREFIX_RE = re.compile(r"(-?\d+\.\d+)")
DOCTYPE_ENTITY_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


def _parse_safe_svg(svg_path: str) -> ET.Element:
    content = Path(svg_path).read_text(encoding="utf-8")
    if DOCTYPE_ENTITY_RE.search(content):
        raise ValueError(f"SVG enthält unzulässige DOCTYPE/ENTITY-Deklarationen: {svg_path}")
    return ET.fromstring(content)

def propagate_group_styles(root: ET.Element) -> None:
    """
    Überträgt fill-/stroke-/style-Attribute von <g>-Elementen
    auf alle untergeordneten Tag-Elemente, damit bei der
    Normalisierung keine Informationen verloren gehen.
    """
    for g in list(root.findall('.//{*}g')):
        grp_fill   = g.get('fill', '')
        grp_stroke = g.get('stroke', '')
        grp_style  = g.get('style', '')
        # Für alle Nachfahren (außer sich selbst) die Gruppen-Styles
        for child in list(g.iter()):
            if child is g:
                continue
            # style zusammenführen
            existing = child.get('style', '')
            merged  = ';'.join(filter(None, [grp_style, existing]))
            if merged:
                child.set('style', merged)
            # inline-Attribute übertragen, falls nicht vorhanden
            if grp_fill and child.get('fill') in (None, ''):
                child.set('fill', grp_fill)
            if grp_stroke and child.get('stroke') in (None, ''):
                child.set('stroke', grp_stroke)
        # Gruppen-Attribute entfernen
        for attr in ['fill', 'stroke', 'style', 'opacity', 'display', 'visibility']:
            g.attrib.pop(attr, None)

def combine_svgs(temp_dir: str, current_dir: str) -> None:
    """
    Liest filelist.toml aus current_dir/filelist,
    gruppiert SVGs in temp_dir/output_svgs nach ihrem Wert (basierend auf PREFIX im Namen),
    und speichert je Gruppe ein kombiniertes SVG in temp_dir/combined_svgs.
    """
    # 1) Load TOML
    toml_path = os.path.join(current_dir, 'filelist', 'filelist.toml')
    if not os.path.isfile(toml_path):
        raise FileNotFoundError(f'TOML nicht gefunden: {toml_path}')
    with open(toml_path, 'rb') as tf:
        data = tomllib.load(tf).get('files', {})

    # 2) Mapping: PREFIX -> value
    prefix_map: dict[str, float] = {}
    for key, val in data.items():
        m = PREFIX_RE.search(key)
        if m:
            prefix_map[m.group(1)] = val
        else:
            print(f"Warnung: Ungültiger TOML-Key: {key}")

    # 3) SVG input folder
    svg_in = os.path.join(temp_dir, 'output_svgs')
    if not os.path.isdir(svg_in):
        raise FileNotFoundError(f'SVG-Input nicht gefunden: {svg_in}')

    # 4) Group files by value
    groups: dict[float, list[str]] = {}
    for fname in os.listdir(svg_in):
        if not fname.lower().endswith('.svg'):
            continue
        m = PREFIX_RE.search(fname)
        if not m:
            print(f"Überspringe ohne PREFIX: {fname}")
            continue
        prefix = m.group(1)
        if prefix not in prefix_map:
            print(f"Kein Wert für PREFIX {prefix}, Datei {fname} übersprungen.")
            continue
        val = prefix_map[prefix]
        groups.setdefault(val, []).append(fname)

    # 5) Ensure output folder
    svg_out = os.path.join(temp_dir, 'combined_svgs')
    os.makedirs(svg_out, exist_ok=True)

    # Tags, die stets als reine Linien behandelt werden
    line_tags = {'line', 'polyline'}

    # 6) Merge per group
    for val, files in groups.items():
        # clean name: remove '-', replace '.' with '_'
        name = str(val).lstrip('-').replace('.', '_') + '.svg'
        out_path = os.path.join(svg_out, name)
        combined_root = None
        combined_tree = None

        for fname in sorted(files):
            path = os.path.join(svg_in, fname)
            try:
                root = _parse_safe_svg(path)
            except (ET.ParseError, ValueError, OSError) as exc:
                print(f"Parse-Fehler ({exc}): {path}")
                continue

            # --- Neuer Schritt: Grupp-Stile übernehmen ---
            propagate_group_styles(root)

            # Normiere Elemente
            for elem in root.iter():
                tag = elem.tag.split('}')[-1].lower()
                orig_fill   = elem.get('fill', '')
                orig_stroke = elem.get('stroke', '')
                style       = elem.get('style', '')

                is_stroke = (orig_stroke.lower() not in ('', 'none')) or ('stroke:' in style)
                is_fill   = (orig_fill.lower() not in ('', 'none')) and ('fill:none' not in style)

                # Linien-Tags immer als reine Stroke-Elemente behandeln
                if tag in line_tags:
                    is_stroke = True
                    is_fill   = False

                # Entferne alle typischen Attribute
                for a in ['fill', 'stroke', 'style', 'opacity', 'display', 'visibility']:
                    elem.attrib.pop(a, None)

                # Setze neu je nach Typ
                if is_stroke and not is_fill:
                    elem.set('fill', 'none')
                    elem.set('stroke', 'black')
                else:
                    elem.set('fill', 'black')
                    elem.set('stroke', 'black')
                elem.set('opacity', '1')

            # Kombinieren ins Ergebnis-SVG
            if combined_root is None:
                combined_tree = ET.ElementTree(ET.Element(root.tag, root.attrib))
                combined_root = combined_tree.getroot()
            for c in list(root):
                combined_root.append(c)

        # 7) Schreiben, falls etwas kombiniert wurde
        if combined_root is not None:
            # Namespace beibehalten
            if '}' in combined_root.tag:
                uri = combined_root.tag.split('}')[0].strip('{')
                ET.register_namespace('', uri)
            combined_tree.write(out_path, encoding='utf-8', xml_declaration=True)
            print(f"Erstellt: {out_path}")
        else:
            print(f"Keine gültigen SVGs für Wert {val}.")
