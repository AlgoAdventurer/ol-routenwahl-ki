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
import math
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

def run_pipeline(
    input_svg,
    output_dir,
    temp_dir=None,
    *,
    project_dir=None,
    dpi=dpi,
    scale_factor=scale_factor,
    var_epsilon=var_epsilon,
    var_gamma=var_gamma,
    trainCycles=trainCycles,
    gradient=gradient,
    gradientStart=gradientStart,
    num_processes=num_processes,
    distance_multiplier=distance_multiplier,
    control_coords=None,
    show_results_gui=True,
    plot_dpi=300,
):
    """Führt die komplette Routenwahl-Pipeline aus (auch headless/testbar)."""
    if isinstance(dpi, bool) or not isinstance(dpi, (int, float)) or not math.isfinite(dpi) or dpi <= 0:
        raise ValueError(f"dpi muss eine endliche Zahl grösser als 0 sein (erhalten: {dpi}).")
    if isinstance(scale_factor, bool) or not isinstance(scale_factor, (int, float)) or not math.isfinite(scale_factor) or scale_factor <= 0:
        raise ValueError(f"scale_factor muss eine endliche Zahl grösser als 0 sein (erhalten: {scale_factor}).")
    if isinstance(trainCycles, bool) or not isinstance(trainCycles, (int, float)) or not math.isfinite(trainCycles) or trainCycles <= 0:
        raise ValueError(f"trainCycles muss eine endliche Zahl grösser als 0 sein (erhalten: {trainCycles}).")
    if isinstance(plot_dpi, bool) or not isinstance(plot_dpi, (int, float)) or not math.isfinite(plot_dpi) or plot_dpi <= 0:
        raise ValueError(f"plot_dpi muss eine endliche Zahl grösser als 0 sein (erhalten: {plot_dpi}).")
    if isinstance(var_epsilon, bool) or not isinstance(var_epsilon, (int, float)) or not math.isfinite(var_epsilon) or not (0 <= var_epsilon <= 1):
        raise ValueError(f"var_epsilon muss zwischen 0 und 1 liegen (erhalten: {var_epsilon}).")
    if isinstance(var_gamma, bool) or not isinstance(var_gamma, (int, float)) or not math.isfinite(var_gamma) or not (0 <= var_gamma <= 1):
        raise ValueError(f"var_gamma muss zwischen 0 und 1 liegen (erhalten: {var_gamma}).")
    if isinstance(distance_multiplier, bool) or not isinstance(distance_multiplier, (int, float)) or not math.isfinite(distance_multiplier) or distance_multiplier <= 0:
        raise ValueError(f"distance_multiplier muss eine endliche Zahl grösser als 0 sein (erhalten: {distance_multiplier}).")

    current_dir = Path(project_dir).resolve() if project_dir is not None else Path(__file__).parent.resolve()
    input_svg_path = Path(input_svg)
    output_dir_path = Path(output_dir)
    if not input_svg_path.exists():
        raise FileNotFoundError(f"Eingabe-SVG nicht gefunden: {input_svg_path}")

    output_dir_path.mkdir(parents=True, exist_ok=True)
    temp_dir_path = Path(temp_dir) if temp_dir is not None else output_dir_path / "temp"
    temp_dir_path.mkdir(parents=True, exist_ok=True)

    main_dpi_val = dpi * scale_factor

    # aufteilen der SVG-Datei in einzelne Objekte
    svgex.extract_svg_objects(input_svg_path, temp_dir_path)

    # Kopieren der SVG-Datei in das temporäre Verzeichnis nach Objekten gruppiert
    svguse.combine_svgs(temp_dir_path, current_dir)

    # Konvertieren der SVG-Dateien in PNGs
    svgconv.convert_all_svgs(temp_dir_path, dpi, num_processes)

    # Kopieren der Start- und Endpunkte sowie der Kontrollpunkte. Anschliessendes zählen der Kontrollpunkte
    controls_count = scancont.count_controls(temp_dir_path, current_dir)
    print(f"Anzahl der Kontrollpunkte: {controls_count}")

    # Hauptbild in voller Auflösung konvertieren
    main_png = temp_dir_path / "main_image.png"
    inkscape_path = svgconv.find_inkscape_executable()
    if not svgconv._convert_single_svg(input_svg_path, main_png, inkscape_path, main_dpi_val):
        raise RuntimeError("Fehler beim Konvertieren des Hauptbildes.")

    # PNGs in CSV umwandeln
    controls_png_dir = temp_dir_path / "output_pngs"
    output_csv = temp_dir_path / "main_map.csv"
    main_matrix = pngcsv.combine_pngs_to_csv(controls_png_dir, output_csv)

    if main_matrix is None:
        raise RuntimeError("Keine gültige Matrix erzeugt.")

    # Start- und Endpunkt sowie Kontrollpunkte auswählen (oder vorab übergebene Koordinaten nutzen)
    if control_coords is None:
        if controls_count and controls_count > 0:
            control_coords = startfin.select_controls(controls_count, main_matrix, main_png)
        else:
            print("Keine Kontrollpunkte automatisch erkannt. Freie Auswahl bis 'Fertig'.")
            control_coords = startfin.select_controls_freeform(main_matrix, main_png)

    if control_coords is None or len(control_coords) < 2:
        print("Es wurden zu wenig Punkte gewählt (mind. Start und Ziel). Beende.")
        return {"status": "cancelled", "controls": control_coords or [], "trained": []}
    print(f"Ausgewählte Kontrollpunkte: {control_coords}")

    # erstellen der CSV-Dateien und Matrizen für die einzelnen Kontrollpunkte
    matrices = segmat.generate_segment_matrices(
        main_matrix, control_coords, gradient=gradient, gradientStart=gradientStart
    )
    print(f"Erstellte Matrizen: {len(matrices)}")

    # Berechnen der Distanzen zwischen den Kontrollpunkten
    distances = segmat.calculate_distances(control_coords)
    print(f"Berechnete Distanzen: {distances}")

    # Berechnen der Trainingszyklen für jede Matrix (mind. 1 Zyklus auch bei Distanz 0)
    trainCycles_per_matrix = [max(1, int(trainCycles * dist)) for dist in distances]
    print(f"Trainingszyklen pro Matrix: {trainCycles_per_matrix}")

    # Trainieren des Agenten für jede Matrix
    trained = trainer.train_all_agents(
        matrices,
        var_epsilon,
        var_gamma,
        trainCycles_per_matrix,
        temp_dir_path,
        output_dir_path,
        main_png,
        distance_multiplier,
        num_processes,
        plot_dpi=plot_dpi,
    )

    # Anzeigen der Trainingsresultate
    results.show_all_results(
        temp_dir_path,
        output_dir_path,
        main_png,
        len(control_coords),
        main_matrix,
        scale_factor,
        show=show_results_gui,
        dpi=plot_dpi,
    )

    return {
        "status": "ok",
        "controls_count": controls_count,
        "controls": list(control_coords),
        "trained": trained,
        "main_matrix": main_matrix,
    }


if __name__ == "__main__":
    # Auswahl der Datei und der Ordner
    print("Wähle das Input SVG aus...")
    input_svg = chfile.choose_file()

    temp_dir = None
    if not create_temp_dir:
        print("Wähle das Zwischenverzeichnis für die temporären Dateien aus...")
        temp_dir = chfile.choose_folder()

    print("Wähle den Ordner aus, in dem die Dateien am Ende gespeichert werden...")
    output_dir = chfile.choose_folder()

    # Überprüfen, ob die Eingabedatei und der Ausgabepfad gültig sind
    if input_svg is None or output_dir is None:
        print("Ungültige Eingabedatei oder Ausgabepfad.")
        sys.exit(1)

    if not create_temp_dir and temp_dir is None:
        print("Ungültiges temporäres Verzeichnis.")
        sys.exit(1)

    try:
        run_pipeline(input_svg, output_dir, temp_dir=temp_dir)
    except Exception as exc:
        print(f"Abbruch: {exc}")
        sys.exit(1)