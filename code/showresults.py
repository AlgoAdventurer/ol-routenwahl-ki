# importieren der benötigten Bibliotheken
import math
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path


def show_all_results(temp_dir, output_dir, main_png, controls_count, main_matrix, scale_factor, show=True, dpi=300):
    if isinstance(controls_count, bool) or not isinstance(controls_count, (int, np.integer)) or int(controls_count) < 0:
        raise ValueError(f"controls_count muss eine Ganzzahl >= 0 sein (erhalten: {controls_count!r}).")
    controls_count = int(controls_count)
    if isinstance(scale_factor, bool) or not isinstance(scale_factor, (int, float)) or not math.isfinite(scale_factor) or scale_factor <= 0:
        raise ValueError(f"scale_factor muss eine endliche Zahl grösser als 0 sein (erhalten: {scale_factor}).")
    if isinstance(dpi, bool) or not isinstance(dpi, (int, float)) or not math.isfinite(dpi) or dpi <= 0:
        raise ValueError(f"dpi muss eine endliche Zahl grösser als 0 sein (erhalten: {dpi}).")
    if main_matrix is not None and getattr(main_matrix, "ndim", None) != 2:
        raise ValueError("main_matrix muss eine 2D-Matrix sein.")

    # Liste für alle Pfade
    main_path = []

    # Laden der Resultate über alle Segmente (1-indiziert wie in agenttrainer.py)
    for control_number in range(1, controls_count):
        # versuche zuerst den optimalen Pfad zu laden, falls nicht vorhanden, lade den random Pfad
        path_file = Path(temp_dir) / f"path_control_{control_number}_optimal.npy"
        if not path_file.exists():
            print(f"Optimaler Pfad für Kontrollpunkt {control_number} nicht gefunden.")
            path_file = Path(temp_dir) / f"path_control_{control_number}_random.npy"
        # wenn immer noch nicht vorhanden, überspringe diesen Kontrollpunkt
        if not path_file.exists():
            print(f"Random Pfad für Kontrollpunkt {control_number} nicht gefunden.")
            continue
        try:
            path = np.load(path_file, allow_pickle=False)
        except Exception as e:
            print(f"Pfaddatei {path_file.name} konnte nicht geladen werden: {e}")
            continue
        if path is not None and path.ndim == 2 and path.shape[0] > 0 and path.shape[1] >= 2:
            try:
                xy = np.asarray(path[:, :2], dtype=float)
            except (TypeError, ValueError):
                continue
            if np.all(np.isfinite(xy)):
                main_path.append(xy)

    # Aus allen Pfaden einen einzigen Gesamtpfad bilden (echte Übergangs-Duplikate vermeiden)
    single_path = []
    for i, xy in enumerate(main_path):
        if i < len(main_path) - 1 and len(xy) > 0 and tuple(xy[-1]) == tuple(main_path[i + 1][0]):
            xy = xy[:-1]
        single_path.extend(map(tuple, xy))

    # Hintergrundbild laden
    img_np = None
    try:
        with Image.open(main_png) as loaded:
            rgb = loaded.convert("RGB")
            img_size = rgb.size
            img_np = np.asarray(rgb)
    except Exception as e:
        img_size = None
        print(f"Hintergrundbild konnte nicht geladen werden: {e}")

    # Erwartete Bildgrösse (scale_factor * Matrix)
    if main_matrix is not None:
        h, w = main_matrix.shape
        expected_size = (max(1, int(w * scale_factor)), max(1, int(h * scale_factor)))
        if img_np is not None:
            if img_size != expected_size:
                print(f"Achtung: Bildgrösse {img_size} passt nicht zur erwarteten Grösse {expected_size} ")
        else:
            img_np = np.zeros((expected_size[1], expected_size[0], 3), dtype=np.uint8)
    elif img_np is None:
        img_np = np.zeros((10, 10, 3), dtype=np.uint8)

    # Anzeige vorbereiten (mit try/finally gegen Figure-Leaks)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    filename = out_root / "all_controls.png"

    fig, ax = plt.subplots(figsize=(6, 6))
    try:
        ax.imshow(img_np, origin="upper")
        ax.grid(color="gray", linewidth=0.3)
        ax.set_aspect("equal")

        # Gesamtpfad plotten – auf Bildgrösse skalieren
        if single_path:
            path_arr = np.array(single_path, dtype=float)
            path_arr *= float(scale_factor)
            xs = path_arr[:, 0]
            ys = path_arr[:, 1]
            
            ax.plot(ys, xs, "-r", linewidth=2, label="gesamter Weg")
            ax.scatter(ys[0],  xs[0],  c="lime", s=100, marker="o", label="Start")
            ax.scatter(ys[-1], xs[-1], c="red",  s=120, marker="*", label="Ziel")

        # Titel, Legende, Layout
        ax.set_title("Alle Kontrollpunkte")
        if single_path:
            ax.legend(loc="upper right", fontsize="small")
        fig.tight_layout()
        fig.savefig(filename, format="png", dpi=dpi, bbox_inches="tight")

        if show:
            plt.show()
    finally:
        plt.close(fig)
