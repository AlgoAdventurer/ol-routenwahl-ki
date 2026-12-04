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
import argparse
import math
import sys
from pathlib import Path
from multiprocessing import cpu_count
import numpy as np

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
    seed=None,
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
    if isinstance(gradient, bool) or not isinstance(gradient, (int, float)) or not math.isfinite(gradient):
        raise ValueError(f"gradient muss eine endliche Zahl sein (erhalten: {gradient!r}).")
    if isinstance(gradientStart, bool) or not isinstance(gradientStart, (int, float)) or not math.isfinite(gradientStart):
        raise ValueError(f"gradientStart muss eine endliche Zahl sein (erhalten: {gradientStart!r}).")
    if num_processes is not None and (isinstance(num_processes, bool) or not isinstance(num_processes, int) or num_processes <= 0):
        raise ValueError(f"num_processes muss eine Ganzzahl grösser als 0 sein (erhalten: {num_processes!r}).")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not (0 <= seed < 2**32)):
        raise ValueError(f"seed muss eine Ganzzahl zwischen 0 und {2**32 - 1} sein (erhalten: {seed!r}).")

    current_dir = Path(project_dir).resolve() if project_dir is not None else Path(__file__).parent.resolve()
    if isinstance(input_svg, str) and not input_svg.strip():
        raise ValueError("input_svg darf nicht leer sein.")
    if isinstance(output_dir, str) and not output_dir.strip():
        raise ValueError("output_dir darf nicht leer sein.")
    if temp_dir is not None and isinstance(temp_dir, str) and not temp_dir.strip():
        raise ValueError("temp_dir darf nicht leer sein.")
    input_svg_path = Path(input_svg)
    output_dir_path = Path(output_dir)
    if not input_svg_path.is_file():
        raise FileNotFoundError(f"Eingabe-SVG nicht gefunden oder keine Datei: {input_svg_path}")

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
        seed=seed,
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


def parse_controls_arg(raw: str) -> list[tuple[int, int]]:
    """Parst Kontrollpunkt-Koordinaten im Format 'zeile,spalte;zeile,spalte;...'."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("controls darf nicht leer sein (Format: 'z1,s1;z2,s2').")
    coords: list[tuple[int, int]] = []
    for part in raw.split(";"):
        token = part.strip()
        if not token:
            continue
        pieces = [p.strip() for p in token.split(",")]
        if len(pieces) != 2:
            raise ValueError(f"Ungültiges Koordinatenpaar {token!r} (erwartet 'zeile,spalte').")
        try:
            row, col = int(pieces[0]), int(pieces[1])
        except ValueError as exc:
            raise ValueError(f"Koordinaten müssen ganze Zahlen sein: {token!r}") from exc
        if row < 0 or col < 0:
            raise ValueError(f"Koordinaten müssen >= 0 sein: {(row, col)}")
        coords.append((row, col))
    if len(coords) < 2:
        raise ValueError("Mindestens zwei Kontrollpunkte (Start und Ziel) erforderlich.")
    return coords


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OL-Routenwahl-KI: Verarbeitet eine SVG-OL-Karte und trainiert RL-Routen."
    )
    parser.add_argument("--input", dest="input_svg", help="Pfad zur Eingabe-SVG-Karte")
    parser.add_argument("--output", dest="output_dir", help="Ausgabeordner für Plots und Ergebnisse")
    parser.add_argument("--temp", dest="temp_dir", help="Optionaler Ordner für temporäre Dateien")
    parser.add_argument(
        "--controls",
        help="Optionale Kontrollpunkte (Matrix-Koordinaten 'zeile,spalte;zeile,spalte;...') für Headless-Betrieb",
    )
    parser.add_argument("--dpi", type=float, default=dpi, help=f"Basis-DPI für PNG-Export (Standard: {dpi})")
    parser.add_argument("--scale-factor", type=float, default=scale_factor, help=f"Anzeige-Skalierung (Standard: {scale_factor})")
    parser.add_argument("--epsilon", type=float, default=var_epsilon, help=f"Explorationsrate (Standard: {var_epsilon})")
    parser.add_argument("--gamma", type=float, default=var_gamma, help=f"Diskontfaktor (Standard: {var_gamma})")
    parser.add_argument("--train-cycles", type=int, default=trainCycles, help=f"Basistrainingszyklen (Standard: {trainCycles})")
    parser.add_argument("--gradient", type=float, default=gradient, help=f"Gradientenstärke (Standard: {gradient})")
    parser.add_argument("--gradient-start", type=float, default=gradientStart, help=f"Gradienten-Startwert (Standard: {gradientStart})")
    parser.add_argument("--distance-multiplier", type=float, default=distance_multiplier, help=f"Diagonal-Faktor (Standard: {distance_multiplier})")
    parser.add_argument("--processes", type=int, default=num_processes, help="Anzahl paralleler Prozesse")
    parser.add_argument("--plot-dpi", type=float, default=300, help="DPI für Ergebnis-Plots (Standard: 300)")
    parser.add_argument("--seed", type=int, default=None, help="Optionaler Zufalls-Seed für reproduzierbares Training")
    parser.add_argument("--no-gui", action="store_true", help="Kein interaktives Matplotlib-Fenster am Ende öffnen")
    return parser


def cli(argv=None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    input_svg = args.input_svg
    output_dir = args.output_dir
    temp_dir = args.temp_dir

    # Interaktiver Fallback per Tkinter nur, wenn weder --input noch --output noch --no-gui gesetzt sind
    if input_svg is None and output_dir is None and not args.no_gui and args.controls is None:
        print("Wähle das Input SVG aus...")
        input_svg = chfile.choose_file()

        if not create_temp_dir and temp_dir is None:
            print("Wähle das Zwischenverzeichnis für die temporären Dateien aus...")
            temp_dir = chfile.choose_folder()

        print("Wähle den Ordner aus, in dem die Dateien am Ende gespeichert werden...")
        output_dir = chfile.choose_folder()

    if not (isinstance(input_svg, str) and input_svg.strip()) or not (isinstance(output_dir, str) and output_dir.strip()):
        print("Ungültige Eingabedatei oder Ausgabepfad (im CLI-Modus --input und --output angeben).")
        return 1

    if temp_dir is not None and (not isinstance(temp_dir, str) or not temp_dir.strip()):
        print("Ungültiges temporäres Verzeichnis (--temp darf nicht leer sein).")
        return 1

    if not create_temp_dir and temp_dir is None and args.input_svg is None:
        print("Ungültiges temporäres Verzeichnis.")
        return 1

    try:
        parsed_controls = parse_controls_arg(args.controls) if args.controls is not None else None
        if args.seed is not None:
            if not (0 <= args.seed < 2**32):
                raise ValueError(f"seed muss zwischen 0 und {2**32 - 1} liegen (erhalten: {args.seed}).")
            np.random.seed(args.seed)
        res = run_pipeline(
            input_svg,
            output_dir,
            temp_dir=temp_dir,
            dpi=args.dpi,
            scale_factor=args.scale_factor,
            var_epsilon=args.epsilon,
            var_gamma=args.gamma,
            trainCycles=args.train_cycles,
            gradient=args.gradient,
            gradientStart=args.gradient_start,
            num_processes=args.processes,
            distance_multiplier=args.distance_multiplier,
            control_coords=parsed_controls,
            show_results_gui=not args.no_gui,
            plot_dpi=args.plot_dpi,
            seed=args.seed,
        )
        return 0 if res.get("status") == "ok" else 1
    except Exception as exc:
        print(f"Abbruch: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(cli())