# filechooser.py

# Bibliotheken importieren
import tkinter as tk
from tkinter import filedialog
from pathlib import Path

def choose_file():
    # Tkinter-Fenster erstellen und verstecken
    root = tk.Tk()
    root.withdraw()

    # Dateiauswahldialog öffnen
    dateipfad = filedialog.askopenfilename(title="Input SVG-Datei wählen", filetypes=[("SVG-Dateien", "*.svg")])

    # Fenster schliessen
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
    # Tkinter-Fenster erstellen und verstecken
    root = tk.Tk()
    root.withdraw()

    # Ordnerauswahldialog öffnen
    ordnerpfad = filedialog.askdirectory(title="Ordner wählen")

    # Fenster schliessen
    root.destroy()
    
    # Pfad zurückgeben oder None, wenn kein Ordner ausgewählt wurde
    if ordnerpfad:
        ordnerpfad = Path(ordnerpfad)
        print(f"Ausgewählter Ordnerpfad: {ordnerpfad}")
        return ordnerpfad
    else:
        print("Kein Ordner ausgewählt.")
        return None
    