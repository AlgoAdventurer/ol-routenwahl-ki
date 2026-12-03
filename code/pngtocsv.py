# pngtocsv.py

import csv
import re
from pathlib import Path
import numpy as np
from PIL import Image

FILENAME_RE = re.compile(r"^(-?\d+)(?:_(\d+))?\.png$")

def combine_pngs_to_csv(png_dir: Path, csv_path: Path, background: float = -1.0) -> np.ndarray | None:
    png_dir = Path(png_dir)
    csv_path = Path(csv_path)

    if not png_dir.is_dir():
        raise FileNotFoundError(f"PNG-Verzeichnis nicht gefunden: {png_dir}")

    # 1) Liste aller (value, file)-Tupel erstellen
    files_and_values = []
    for png in png_dir.glob("*.png"):
        m = FILENAME_RE.match(png.name)
        if not m:
            print(f"Überspringe ungültige Datei: {png.name}")
            continue
        int_part, dec_part = m.groups()
        number = float(f"{int_part}.{dec_part}") if dec_part else float(int_part)
        value = -number
        files_and_values.append((value, png))

    if not files_and_values:
        print(f"Keine gültigen PNG-Dateien in: {png_dir}")
        return

    # 2) Sortieren nach value (ascending: -20, -10, ..., -1, 0, ...)
    files_and_values.sort(key=lambda tv: tv[0])
    sorted_pngs = [tv[1] for tv in files_and_values]

    # 3) Bildgroesse bestimmen
    with Image.open(sorted_pngs[0]) as sample:
        width, height = sample.size

    matrix = np.full((height, width), background, dtype=float)

    # 4) In dieser sortierten Reihenfolge ueberlagern
    for value, png in files_and_values:
        with Image.open(png) as img:
            arr = np.array(img.convert('L').resize((width, height), Image.NEAREST))

        mask = arr < 255
        matrix[mask] = value
        print(f"Verarbeitet {png.name}: {mask.sum()} Pixel = {value}")

    # 5) Speichern (ohne externe pandas-Abhängigkeit)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(matrix.tolist())
    print(f"CSV gespeichert: {csv_path}")
    return matrix