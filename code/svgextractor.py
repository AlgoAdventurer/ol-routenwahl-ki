# svgextractor.py

from pathlib import Path
from bs4 import BeautifulSoup
import copy
import re

RESERVED_WIN_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *{f"COM{i}" for i in range(1, 10)},
    *{f"LPT{i}" for i in range(1, 10)},
}


NON_RENDERABLE_CONTAINERS = {
    "defs", "clippath", "mask", "pattern", "symbol", "metadata", "style",
}


def is_meaningful_id(id_str):
    id_str = str(id_str).strip().lower()
    if not id_str or id_str.startswith(("path", "g", "id")) or id_str.isnumeric():
        return False
    return True


def _is_inside_non_renderable(el) -> bool:
    node = el
    while node is not None:
        name = getattr(node, "name", None)
        if isinstance(name, str) and name.split(":")[-1].lower() in NON_RENDERABLE_CONTAINERS:
            return True
        node = node.parent
    return False


def _sanitize_filename(el_id: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", el_id.replace(" ", "_"))
    cleaned = cleaned.replace("..", "_").strip(" .")
    stem = cleaned.split(".", 1)[0].upper() if cleaned else ""
    if not cleaned or stem in RESERVED_WIN_NAMES:
        cleaned = f"svg_{cleaned or 'item'}"
    return cleaned


def extract_svg_objects(svg_path, temp_dir):
    # SVG-Datei einlesen (utf-8-sig entfernt optionales UTF-8-BOM)
    with open(svg_path, "r", encoding="utf-8-sig") as file:
        svg_content = file.read()

    if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", svg_content, re.IGNORECASE):
        raise ValueError("SVG enthält unzulässige DOCTYPE/ENTITY-Deklarationen.")

    # Parsen
    soup = BeautifulSoup(svg_content, "xml")
    svg_tag = soup.find("svg")
    if svg_tag is None:
        raise ValueError(f"Kein <svg>-Root-Element in '{svg_path}' gefunden.")
    svg_attrs = {k: (list(v) if isinstance(v, list) else v) for k, v in svg_tag.attrs.items()}

    # Alle renderbaren Elemente mit sinnvoller ID sammeln (Root-<svg> und <defs>-Inhalte auslassen)
    elements = soup.find_all(attrs={"id": True})
    filtered_elements = {
        el["id"]: el
        for el in elements
        if el is not svg_tag
        and not _is_inside_non_renderable(el)
        and is_meaningful_id(el["id"])
    }

    # Zielverzeichnis erstellen
    output_dir = (Path(temp_dir) / "output_svgs").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Einzel-SVGs schreiben (mit Kollisionsschutz, auch case-insensitiv für Windows)
    used_names: set[str] = set()
    written = 0
    for el_id, el in filtered_elements.items():
        new_soup = BeautifulSoup(features="xml")
        new_svg = new_soup.new_tag("svg", attrs=dict(svg_attrs))
        new_svg.append(copy.copy(el))
        new_soup.append(new_svg)

        base_name = _sanitize_filename(el_id)
        safe_filename = base_name
        suffix = 2
        while safe_filename.lower() in used_names:
            safe_filename = f"{base_name}_{suffix}"
            suffix += 1
        used_names.add(safe_filename.lower())

        output_path = (output_dir / f"{safe_filename}.svg").resolve()
        if not output_path.is_relative_to(output_dir):
            raise ValueError(f"Ungültiger Zielpfad ausserhalb von output_svgs: {el_id!r}")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(str(new_soup))
        written += 1

    print(f"{written} SVG-Dateien wurden in '{output_dir}' gespeichert.")