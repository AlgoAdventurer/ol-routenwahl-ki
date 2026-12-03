# svgconverter.py

from pathlib import Path
from multiprocessing import Pool, cpu_count
import subprocess
import shutil
import sys

def find_inkscape_executable():
    """
    Findet den Pfad zur Inkscape-Executable (im PATH oder bekannten Ordnern).
    """
    if shutil.which("inkscape"):
        return "inkscape"
    
    possible_paths = [
        Path("C:/Program Files/Inkscape/bin/inkscape.exe"),
        Path("C:/Program Files/Inkscape/inkscape.exe"),
        Path("C:/Program Files (x86)/Inkscape/inkscape.exe")
    ]
    for path in possible_paths:
        if path.exists():
            return str(path)

    print("❌ Inkscape wurde nicht gefunden.")
    sys.exit(1)

def _convert_single_svg(svg_path, png_path, inkscape_path, dpi=300):
    """
    Konvertiert eine einzelne SVG-Datei zu PNG mit dem angegebenen Inkscape-Pfad.
    """
    resolved_svg = Path(svg_path).resolve()
    resolved_png = Path(png_path).resolve()
    try:
        subprocess.run([
            inkscape_path,
            str(resolved_svg),
            "--export-type=png",
            f"--export-filename={resolved_png}",
            f"--export-dpi={int(dpi)}"
        ], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Fehler bei {resolved_svg.name}: {e}")

def convert_all_svgs(temp_dir, dpi, num_processes=None):
    """
    Findet alle SVG-Dateien im temp_dir/output_svgs und wandelt sie in PNGs um,
    speichert sie in temp_dir/output_pngs.
    """
    inkscape_path = find_inkscape_executable()

    input_dir = Path(temp_dir) / "combined_svgs"
    output_dir = Path(temp_dir) / "output_pngs"
    output_dir.mkdir(parents=True, exist_ok=True)

    svg_files = list(input_dir.glob("*.svg"))
    if not svg_files:
        print(f"⚠️ Keine SVG-Dateien gefunden in: {input_dir}")
        return

    # Übergib den Inkscape-Pfad als drittes Element im Task
    tasks = [(svg, output_dir / f"{svg.stem}.png", inkscape_path, dpi) for svg in svg_files]
    process_count = num_processes or cpu_count()

    print(f"{len(tasks)} SVGs werden mit {process_count} Prozessen konvertiert...")

    with Pool(processes=process_count) as pool:
        pool.starmap(_convert_single_svg, tasks)

    print("✅ Konvertierung abgeschlossen.")