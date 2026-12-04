# filechooser.py

from pathlib import Path


def _load_tk():
    """Lädt Tkinter erst bei Bedarf, damit Headless-CLI-Läufe ohne Tk funktionieren."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError(
            "Tkinter ist nicht verfügbar. Nutze im Headless-Modus --input, --output, --controls und --no-gui."
        ) from exc
    return tk, filedialog


def choose_file():
    tk, filedialog = _load_tk()
    # Tkinter-Fenster erstellen und verstecken
    root = tk.Tk()
    root.withdraw()
    try:
        # Dateiauswahldialog öffnen
        dateipfad = filedialog.askopenfilename(title="Input SVG-Datei wählen", filetypes=[("SVG-Dateien", "*.svg")])
    finally:
        # Fenster zuverlässig schliessen
        root.destroy()

    # Pfad zurückgeben oder None, wenn keine Datei ausgewählt wurde
    if dateipfad:
        dateipfad = Path(dateipfad)
        print(f"Ausgewählter Pfad: {dateipfad}")
        return dateipfad
    else:
        print("Keine Datei ausgewählt.")
        return None


def choose_folder():
    tk, filedialog = _load_tk()
    # Tkinter-Fenster erstellen und verstecken
    root = tk.Tk()
    root.withdraw()
    try:
        # Ordnerauswahldialog öffnen
        ordnerpfad = filedialog.askdirectory(title="Ordner wählen")
    finally:
        # Fenster zuverlässig schliessen
        root.destroy()

    # Pfad zurückgeben oder None, wenn kein Ordner ausgewählt wurde
    if ordnerpfad:
        ordnerpfad = Path(ordnerpfad)
        print(f"Ausgewählter Ordnerpfad: {ordnerpfad}")
        return ordnerpfad
    else:
        print("Kein Ordner ausgewählt.")
        return None