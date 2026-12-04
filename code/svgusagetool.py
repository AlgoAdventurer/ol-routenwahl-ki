# svg_combiner.py

import math
import os
import re
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

PREFIX_RE = re.compile(r"(-?\d+\.\d+)")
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


def _clean_css_value(val: str) -> str:
    cleaned = CSS_COMMENT_RE.sub("", val).strip()
    cleaned = IMPORTANT_RE.sub("", cleaned).strip().lower()
    return cleaned


def _normalize_paint(val: str) -> str:
    cleaned = _clean_css_value(val)
    if cleaned == "transparent" or ZERO_ALPHA_COLOR_RE.match(cleaned):
        return "none"
    return cleaned


def _parse_inline_style(style: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    cleaned_style = CSS_COMMENT_RE.sub("", style)
    for declaration in cleaned_style.split(';'):
        if ':' not in declaration:
            continue
        prop, val = declaration.split(':', 1)
        prop_key = prop.strip().lower()
        prop_val = _clean_css_value(val)
        if prop_key:
            parsed[prop_key] = prop_val
    return parsed


SHAPE_TAGS = {
    'path', 'rect', 'circle', 'ellipse', 'polygon', 'polyline', 'line', 'text', 'tspan'
}
NON_RENDERABLE_CONTAINERS = {'defs', 'clippath', 'mask', 'pattern', 'symbol', 'metadata', 'style'}


def _is_zero_opacity(val: str) -> bool:
    cleaned = val.strip().lower()
    if not cleaned:
        return False
    if cleaned.endswith('%'):
        cleaned = cleaned[:-1].strip()
    try:
        num = float(cleaned)
    except ValueError:
        return False
    return math.isfinite(num) and num <= 0.0


def _format_inline_style(style_map: dict[str, str]) -> str:
    return ';'.join(f'{k}:{v}' for k, v in style_map.items())


def _collect_non_renderable(root: ET.Element) -> set[int]:
    skipped: set[int] = set()
    for elem in root.iter():
        tag = elem.tag.split('}')[-1].lower()
        if tag in NON_RENDERABLE_CONTAINERS:
            for desc in elem.iter():
                skipped.add(id(desc))
    return skipped


def propagate_group_styles(root: ET.Element) -> None:
    """
    Überträgt fill-/stroke-/style-/display-/visibility-Attribute von <svg>- und
    <g>-Containern kaskadierend auf direkte Kindelemente (in Dokumentreihenfolge),
    damit innere Gruppen und eigene Kind-Attribute stets Vorrang vor äusseren behalten.
    """
    non_renderable = _collect_non_renderable(root)
    managed_style_keys = {
        'fill', 'stroke', 'opacity', 'fill-opacity', 'stroke-opacity', 'display', 'visibility',
    }
    containers = [root, *root.findall('.//{*}g')]
    for g in containers:
        if id(g) in non_renderable:
            continue
        grp_style = _parse_inline_style(g.get('style', ''))
        grp_fill = _normalize_paint(grp_style.get('fill', g.get('fill', '')))
        grp_stroke = _normalize_paint(grp_style.get('stroke', g.get('stroke', '')))
        grp_opacity = _clean_css_value(grp_style.get('opacity', g.get('opacity', '')))
        grp_fill_opacity = _clean_css_value(grp_style.get('fill-opacity', g.get('fill-opacity', '')))
        grp_stroke_opacity = _clean_css_value(grp_style.get('stroke-opacity', g.get('stroke-opacity', '')))
        grp_display = _clean_css_value(grp_style.get('display', g.get('display', '')))
        grp_visibility = _clean_css_value(grp_style.get('visibility', g.get('visibility', '')))
        extra_grp_style = {k: v for k, v in grp_style.items() if k not in managed_style_keys}

        # Nur direkte Kinder aktualisieren: innere <g>-Elemente erben zuerst von aussen
        # und reichen anschliessend den kombinierten Stil an ihre eigenen Kinder weiter.
        for child in list(g):
            if id(child) in non_renderable:
                continue
            child_style = _parse_inline_style(child.get('style', ''))
            child_fill = _normalize_paint(child_style.get('fill', child.get('fill', '')))
            child_stroke = _normalize_paint(child_style.get('stroke', child.get('stroke', '')))
            child_fill_opacity = _clean_css_value(child_style.get('fill-opacity', child.get('fill-opacity', '')))
            child_stroke_opacity = _clean_css_value(child_style.get('stroke-opacity', child.get('stroke-opacity', '')))
            child_visibility = _clean_css_value(child_style.get('visibility', child.get('visibility', '')))

            if extra_grp_style:
                merged_map = dict(extra_grp_style)
                merged_map.update(child_style)
                child.set('style', _format_inline_style(merged_map))

            # display="none" und opacity="0" blenden laut SVG-Spezifikation den gesamten Teilbaum aus
            if grp_display == 'none':
                child.set('display', 'none')
                if 'display' in child_style:
                    child_style = _parse_inline_style(child.get('style', ''))
                    child_style['display'] = 'none'
                    child.set('style', _format_inline_style(child_style))
            elif _is_zero_opacity(grp_opacity):
                child.set('opacity', '0')
                if 'opacity' in child_style:
                    child_style = _parse_inline_style(child.get('style', ''))
                    child_style['opacity'] = '0'
                    child.set('style', _format_inline_style(child_style))
            elif grp_visibility in ('hidden', 'collapse') and not child_visibility:
                child.set('visibility', grp_visibility)

            if grp_fill and not child_fill:
                child.set('fill', grp_fill)
            if grp_stroke and not child_stroke:
                child.set('stroke', grp_stroke)
            if grp_fill_opacity and not child_fill_opacity:
                child.set('fill-opacity', grp_fill_opacity)
            if grp_stroke_opacity and not child_stroke_opacity:
                child.set('stroke-opacity', grp_stroke_opacity)

        # Gruppen-Attribute entfernen
        for attr in ['fill', 'stroke', 'style', 'opacity', 'fill-opacity', 'stroke-opacity', 'display', 'visibility']:
            g.attrib.pop(attr, None)

def _value_to_svg_filename(val: int | float) -> str:
    # clean name: remove '-', replace '.' with '_' (wissenschaftliche Notation festkomma-normalisieren)
    raw_val = str(val).lstrip('-')
    if 'e' in raw_val.lower():
        raw_val = f"{abs(float(val)):.12f}".rstrip('0').rstrip('.') or '0'
    return raw_val.replace('.', '_') + '.svg'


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
    if not isinstance(data, dict):
        raise KeyError("Erwartetes Format: [files] als dict in filelist.toml")

    # 2) Mapping: PREFIX -> value
    prefix_map: dict[str, float] = {}
    for key, val in data.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            print(f"Warnung: Ungültiger numerischer Wert für {key!r}: {val!r}")
            continue
        m = PREFIX_RE.search(key)
        if m:
            prefix_map[m.group(1)] = val
        else:
            print(f"Warnung: Ungültiger TOML-Key: {key}")

    # 3) SVG input folder
    svg_in = os.path.join(temp_dir, 'output_svgs')
    if not os.path.isdir(svg_in):
        raise FileNotFoundError(f'SVG-Input nicht gefunden: {svg_in}')

    # 4) Group files by normalized output filename so colliding values (e.g. -1e-13 & 0) merge instead of overwriting
    groups: dict[str, list[str]] = {}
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
        out_name = _value_to_svg_filename(val)
        groups.setdefault(out_name, []).append(fname)

    # 5) Ensure output folder
    svg_out = os.path.join(temp_dir, 'combined_svgs')
    os.makedirs(svg_out, exist_ok=True)

    # Tags, die stets als reine Linien behandelt werden
    line_tags = {'line', 'polyline'}

    # 6) Merge per group
    svg_out_resolved = Path(svg_out).resolve()
    for name, files in groups.items():
        out_path = (svg_out_resolved / name).resolve()
        if not out_path.is_relative_to(svg_out_resolved):
            raise ValueError(f"Ungültiger Ausgabepfad: {name!r}")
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

            # Normiere nur echte Zeichen-Elemente ausserhalb von <defs>/<clipPath>/<mask>
            non_renderable = _collect_non_renderable(root)
            for elem in root.iter():
                if id(elem) in non_renderable:
                    continue
                tag = elem.tag.split('}')[-1].lower()
                if tag not in SHAPE_TAGS:
                    continue
                orig_fill   = elem.get('fill', '').strip().lower()
                orig_stroke = elem.get('stroke', '').strip().lower()
                orig_opacity = elem.get('opacity', '').strip().lower()
                orig_fill_opacity = elem.get('fill-opacity', '').strip().lower()
                orig_stroke_opacity = elem.get('stroke-opacity', '').strip().lower()
                orig_display = elem.get('display', '').strip().lower()
                orig_visibility = elem.get('visibility', '').strip().lower()
                style_map   = _parse_inline_style(elem.get('style', ''))

                effective_fill   = _normalize_paint(style_map.get('fill', orig_fill))
                effective_stroke = _normalize_paint(style_map.get('stroke', orig_stroke))
                effective_opacity = _clean_css_value(style_map.get('opacity', orig_opacity))
                effective_fill_opacity = _clean_css_value(style_map.get('fill-opacity', orig_fill_opacity))
                effective_stroke_opacity = _clean_css_value(style_map.get('stroke-opacity', orig_stroke_opacity))
                effective_display = _clean_css_value(style_map.get('display', orig_display))
                effective_visibility = _clean_css_value(style_map.get('visibility', orig_visibility))

                if _is_zero_opacity(effective_fill_opacity):
                    effective_fill = 'none'
                if _is_zero_opacity(effective_stroke_opacity):
                    effective_stroke = 'none'

                is_stroke = effective_stroke not in ('', 'none')
                is_fill   = effective_fill not in ('', 'none')
                explicitly_hidden = (
                    effective_display == 'none'
                    or effective_visibility in ('hidden', 'collapse')
                    or _is_zero_opacity(effective_opacity)
                    or (effective_fill == 'none' and effective_stroke in ('', 'none'))
                )

                # Linien-Tags immer als reine Stroke-Elemente behandeln (ausser bei expliziter Ausblendung)
                if tag in line_tags and not explicitly_hidden:
                    if effective_stroke == 'none':
                        is_stroke = False
                        is_fill   = False
                        explicitly_hidden = True
                    else:
                        is_stroke = True
                        is_fill   = False
                        explicitly_hidden = False

                # Entferne alle typischen Attribute
                for a in ['fill', 'stroke', 'style', 'opacity', 'fill-opacity', 'stroke-opacity', 'display', 'visibility']:
                    elem.attrib.pop(a, None)

                # Setze neu je nach Typ
                if explicitly_hidden:
                    elem.set('fill', 'none')
                    elem.set('stroke', 'none')
                elif is_stroke and not is_fill:
                    elem.set('fill', 'none')
                    elem.set('stroke', 'black')
                    elem.set('opacity', '1')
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
            print(f"Keine gültigen SVGs für Gruppe {name}.")
