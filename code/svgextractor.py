# svgextractor.py

from bs4 import BeautifulSoup
import re

def is_meaningful_id(id_str):
    id_str = id_str.lower()
    if id_str.startswith(("path", "g", "id")) or id_str.isnumeric():
        return False
    return True

def extract_svg_objects(svg_path, temp_dir):
    # SVG-Datei einlesen
    with open(svg_path, "r", encoding="utf-8") as file:
        svg_content = file.read()
    
    # Parsen
    soup = BeautifulSoup(svg_content, "xml")
    svg_tag = soup.find("svg")
    svg_attrs = {k: v for k, v in svg_tag.attrs.items()}
    
    # Alle Elemente mit sinnvoller ID sammeln
    elements = soup.find_all(attrs={"id": True})
    filtered_elements = {el['id']: el for el in elements if is_meaningful_id(el['id'])}
    
    # Zielverzeichnis erstellen
    output_dir = temp_dir / "output_svgs"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Einzel-SVGs schreiben
    for el_id, el in filtered_elements.items():
        new_soup = BeautifulSoup(features="xml")
        new_svg = new_soup.new_tag("svg", **svg_attrs)
        new_svg.append(el)
        new_soup.append(new_svg)
        
        safe_filename = re.sub(r'[<>:"/\\|?*]', "_", el_id.replace(" ", "_"))
        output_path = output_dir / f"{safe_filename}.svg"
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(str(new_soup))
    
    print(f"{len(filtered_elements)} SVG-Dateien wurden in '{output_dir}' gespeichert.")