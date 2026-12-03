# importieren der einzelnen Skripte
import code.filechooser as chfile
import code.svgextractor as svgex
import code.svgusagetool as svguse
import code.svgconverter as svgconv
import code.scancontrols as scancont
import code.startandfinish as startfin
import code.pngtocsv as pngcsv
import code.segment_matrices as segmat
import code.agenttrainer as trainer
import code.showresults as results

# importieren der benötigten Bibliotheken
import sys
from pathlib import Path
from multiprocessing import cpu_count

# definieren der Variablen
dpi = 60  # DPI für die PNG-Konvertierung
scale_factor = 3  # Skalierungsfaktor für die Anzeige
main_dpi = dpi * scale_factor  # DPI für das Hauptbild
var_epsilon = 0.15 # Epsilon für Wahrscheinlichkeit, dass der Agent eine zufällige Aktion auswählt
var_gamma = 1 # Gamma für Gewichtung zukünftiger Belohnungen
trainCycles = 300000 # Trainingszyklen mit Abstand zwischen Kontrollpunkten multiplizieren --> Anzahl der Trainingszyklen/Matrix
gradient = 0.05  # Gradientenstärke
gradientStart = 0.8  # Startwert für den Gradienten
num_processes = cpu_count()  # Anzahl der Prozesse für parallele Verarbeitung
distance_multiplier = 1.03  # Multiplikator für die diagonale Distanzberechnung
create_temp_dir = True  # Ob ein temporäres Verzeichnis selbständig erstellt werden soll

if __name__ == "__main__":
    # aktuelles Verzeichnis abrufen
    current_dir = Path(__file__).parent.resolve()

    # Auswahl der Datei und der Ordner
    print("Wähle das Input SVG aus...")
    input_svg = chfile.choose_file()

    if not create_temp_dir:
        print("Wähle das Zwischenverzeichnis für die temporären Dateien aus...")
        temp_dir = chfile.choose_folder()

    print("Wähle den Ordner aus, in dem die Dateien am Ende gespeichert werden...")
    output_dir = chfile.choose_folder()

    # Überprüfen, ob die Eingabedatei und der Ausgabepfad gültig sind
    if input_svg is None or output_dir is None:
        print("Ungültige Eingabedatei oder Ausgabepfad.")
        sys.exit(1)
    
    # Erstellen des temporären Verzeichnisses
    if create_temp_dir:
        temp_dir = output_dir / "temp"
        temp_dir.mkdir(parents=True, exist_ok=True)
    elif temp_dir is None:
        print("Ungültiges temporäres Verzeichnis.")
        sys.exit(1)

    # Überprüfen, ob das temporäre Verzeichnis erstellt wurde
    if not temp_dir.exists():
        print(f"Fehler beim Erstellen des temporären Verzeichnisses: {temp_dir}")
        sys.exit(1)

    # aufteilen der SVG-Datei in einzelne Objekte
    svgex.extract_svg_objects(input_svg, temp_dir)

    # Kopieren der SVG-Datei in das temporäre Verzeichnis nach Objekten gruppiert
    svguse.combine_svgs(temp_dir, current_dir)

    # Konvertieren der SVG-Dateien in PNGs
    svgconv.convert_all_svgs(temp_dir, dpi, num_processes)

    # Kopieren der Start- und Endpunkte sowie der Kontrollpunkte. Anschliessendes zählen der Kontrollpunkte
    controls_count = scancont.count_controls(temp_dir, current_dir)
    print(f"Anzahl der Kontrollpunkte: {controls_count}")

    # Hauptbild in voller Auflösung konvertieren
    main_png = temp_dir / "main_image.png"
    inkscape_path = svgconv.find_inkscape_executable()
    if not svgconv._convert_single_svg(input_svg, main_png, inkscape_path, main_dpi):
        print("Fehler beim Konvertieren des Hauptbildes. Beende.")
        sys.exit(1)

    # PNGs in CSV umwandeln
    controls_png_dir = Path(temp_dir) / "output_pngs"
    output_csv = Path(temp_dir) / "main_map.csv"
    main_matrix = pngcsv.combine_pngs_to_csv(controls_png_dir, output_csv)

    if main_matrix is None:
        print("Keine gültige Matrix erzeugt. Beende.")
        sys.exit(1)

    # Start- und Endpunkt sowie Kontrollpunkte auswählen
    if controls_count and controls_count > 0:
        control_coords = startfin.select_controls(controls_count, main_matrix, main_png)
    else:
        print("Keine Kontrollpunkte automatisch erkannt. Freie Auswahl bis 'Fertig'.")
        control_coords = startfin.select_controls_freeform(main_matrix, main_png)

    if control_coords is None or len(control_coords) < 2:
        print("Es wurden zu wenig Punkte gewählt (mind. Start und Ziel). Beende.")
        sys.exit(0)
    print(f"Ausgewählte Kontrollpunkte: {control_coords}")

    # erstellen der CSV-Dateien und Matrizen für die einzelnen Kontrollpunkte
    matrices = segmat.generate_segment_matrices(main_matrix, control_coords, gradient=gradient, gradientStart=gradientStart)
    print(f"Erstellte Matrizen: {len(matrices)}")

    # Berechnen der Distanzen zwischen den Kontrollpunkten
    distances = segmat.calculate_distances(control_coords)
    print(f"Berechnete Distanzen: {distances}")

    # Berechnen der Trainingszyklen für jede Matrix (mind. 1 Zyklus auch bei Distanz 0)
    trainCycles_per_matrix = [max(1, int(trainCycles * dist)) for dist in distances]
    print(f"Trainingszyklen pro Matrix: {trainCycles_per_matrix}")

    # Trainieren des Agenten für jede Matrix
    trainer.train_all_agents(matrices, var_epsilon, var_gamma, trainCycles_per_matrix, temp_dir, output_dir, main_png, distance_multiplier, num_processes)

    # Anzeigen der Trainingsresultate
    results.show_all_results(temp_dir, output_dir, main_png, len(control_coords), main_matrix, scale_factor)