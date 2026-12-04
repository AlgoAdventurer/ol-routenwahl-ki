# pngtocsv.py

import csv
import math
import re
from pathlib import Path
import numpy as np
from PIL import Image

FILENAME_RE = re.compile(r"^(-?\d+)(?:_(\d+))?\.png$")


def _image_to_grayscale(
    img: Image.Image,
    size: tuple[int, int],
    white_bg: Image.Image | None = None,
) -> np.ndarray:
    """Konvertiert ein PNG in Graustufen; transparente Pixel werden auf Weiss gerendert."""
    bands = img.getbands()
    has_alpha = "A" in bands or "a" in bands or (img.mode == "P" and "transparency" in img.info)
    if has_alpha:
        rgba = img.convert("RGBA")
        bg = white_bg if (white_bg is not None and white_bg.size == rgba.size) else Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        gray = Image.alpha_composite(bg, rgba).convert("L")
    else:
        gray = img.convert("L")
    if gray.size != size:
        gray = gray.resize(size, Image.NEAREST)
    return np.asarray(gray)

def combine_pngs_to_csv(png_dir: Path, csv_path: Path, background: float = -1.0) -> np.ndarray | None:
    if isinstance(background, bool) or not math.isfinite(float(background)):
        raise ValueError(f"background muss eine endliche Zahl sein (erhalten: {background!r}).")
    png_dir = Path(png_dir)
    csv_path = Path(csv_path)

    if not png_dir.is_dir():
        raise FileNotFoundError(f"PNG-Verzeichnis nicht gefunden: {png_dir}")

    # 1) Liste aller (value, file)-Tupel erstellen
    files_and_values = []
    for png in png_dir.glob("*.png"):
        if not png.is_file():
            continue
        m = FILENAME_RE.match(png.name)
        if not m:
            print(f"Überspringe ungültige Datei: {png.name}")
            continue
        int_part, dec_part = m.groups()
        number = float(f"{int_part}.{dec_part}") if dec_part else float(int_part)
        value = 0.0 if number == 0 else -number
        files_and_values.append((value, png))

    if not files_and_values:
        print(f"Keine gültigen PNG-Dateien in: {png_dir}")
        return

    # 2) Deterministisch sortieren nach (value, Dateiname)
    files_and_values.sort(key=lambda tv: (tv[0], tv[1].name))
    sorted_pngs = [tv[1] for tv in files_and_values]

    # 3) Bildgroesse bestimmen
    with Image.open(sorted_pngs[0]) as sample:
        width, height = sample.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Ungültige Bildgrösse {(width, height)} in {sorted_pngs[0].name}")

    matrix = np.full((height, width), background, dtype=float)
    white_bg: Image.Image | None = None

    # 4) In dieser sortierten Reihenfolge ueberlagern
    for value, png in files_and_values:
        with Image.open(png) as img:
            bands = img.getbands()
            needs_alpha = "A" in bands or "a" in bands or (img.mode == "P" and "transparency" in img.info)
            if needs_alpha and white_bg is None and img.size == (width, height):
                white_bg = Image.new("RGBA", (width, height), (255, 255, 255, 255))
            arr = _image_to_grayscale(img, (width, height), white_bg=white_bg)

        mask = arr < 255
        matrix[mask] = value
        print(f"Verarbeitet {png.name}: {mask.sum()} Pixel = {value}")

    # 5) Zeilenweise speichern (ohne externe pandas-Abhängigkeit, O(width) Spitzen-RAM statt O(height*width))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in matrix:
            writer.writerow(row.tolist())
    print(f"CSV gespeichert: {csv_path}")
    return matrix