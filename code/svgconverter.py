# svgconverter.py

import math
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

def _convert_single_svg(svg_path, png_path, inkscape_path, dpi=300, timeout=120):
    """
    Konvertiert eine einzelne SVG-Datei zu PNG mit dem angegebenen Inkscape-Pfad.
    Gibt True bei Erfolg und False bei einem Konvertierungsfehler zurück.
    """
    if isinstance(dpi, bool) or not isinstance(dpi, (int, float)) or not math.isfinite(dpi):
        raise ValueError(f"DPI muss eine endliche Zahl grösser als 0 sein (erhalten: {dpi!r}).")
    dpi_int = int(dpi)
    if dpi_int <= 0:
        raise ValueError(f"DPI muss eine endliche Zahl grösser als 0 sein (erhalten: {dpi}).")
    if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError(f"Timeout muss eine endliche Zahl grösser als 0 sein (erhalten: {timeout!r}).")

    resolved_svg = Path(svg_path).resolve()
    resolved_png = Path(png_path).resolve()
    if not resolved_svg.is_file():
        print(f"Eingabe-SVG nicht gefunden: {resolved_svg}")
        return False
    resolved_png.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [
                inkscape_path,
                str(resolved_svg),
                "--export-type=png",
                f"--export-filename={resolved_png}",
                f"--export-dpi={dpi_int}",
            ],
            check=True,
            timeout=timeout,
        )
        if not resolved_png.is_file() or resolved_png.stat().st_size == 0:
            print(f"Fehler bei {resolved_svg.name}: PNG-Ausgabe fehlt oder ist leer ({resolved_png.name})")
            return False
        return True
    except subprocess.TimeoutExpired:
        print(f"Timeout ({timeout}s) bei {resolved_svg.name}")
        return False
    except (subprocess.CalledProcessError, OSError) as e:
        print(f"Fehler bei {resolved_svg.name}: {e}")
        return False

def convert_all_svgs(temp_dir, dpi, num_processes=None, timeout=120):
    """
    Findet alle SVG-Dateien in temp_dir/combined_svgs und wandelt sie in PNGs um,
    speichert sie in temp_dir/output_pngs.
    """
    if isinstance(dpi, bool) or not isinstance(dpi, (int, float)) or not math.isfinite(dpi):
        raise ValueError(f"DPI muss eine endliche Zahl grösser als 0 sein (erhalten: {dpi!r}).")
    dpi_int = int(dpi)
    if dpi_int <= 0:
        raise ValueError(f"DPI muss eine endliche Zahl grösser als 0 sein (erhalten: {dpi}).")
    if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError(f"Timeout muss eine endliche Zahl grösser als 0 sein (erhalten: {timeout!r}).")
    if num_processes is not None and (isinstance(num_processes, bool) or not isinstance(num_processes, int)):
        raise ValueError(f"num_processes muss eine Ganzzahl sein (erhalten: {num_processes!r}).")

    inkscape_path = find_inkscape_executable()

    input_dir = Path(temp_dir) / "combined_svgs"
    output_dir = Path(temp_dir) / "output_pngs"
    output_dir.mkdir(parents=True, exist_ok=True)

    svg_files = sorted(input_dir.glob("*.svg"))
    if not svg_files:
        print(f"⚠️ Keine SVG-Dateien gefunden in: {input_dir}")
        return []

    tasks = [(svg, output_dir / f"{svg.stem}.png", inkscape_path, dpi_int, timeout) for svg in svg_files]
    requested = num_processes if num_processes is not None else cpu_count()
    process_count = min(max(1, int(requested)), len(tasks))

    print(f"{len(tasks)} SVGs werden mit {process_count} Prozessen konvertiert...")

    if process_count == 1:
        statuses = [_convert_single_svg(*t) for t in tasks]
    else:
        with Pool(processes=process_count) as pool:
            statuses = pool.starmap(_convert_single_svg, tasks)

    failed = [svg.name for (svg, _, _, _, _), ok in zip(tasks, statuses) if not ok]
    if failed:
        raise RuntimeError(
            f"{len(failed)} von {len(tasks)} SVG-Konvertierungen fehlgeschlagen: {', '.join(failed)}"
        )

    print("✅ Konvertierung abgeschlossen.")
    return [png for _, png, _, _, _ in tasks]