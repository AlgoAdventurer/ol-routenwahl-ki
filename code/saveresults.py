# importieren der benötigten Bibliotheken
import math
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path


def show_all_results(temp_dir, output_dir, main_png, controls_count, img_name, main_matrix=None, dpi=300):
    if isinstance(controls_count, bool) or not isinstance(controls_count, (int, np.integer)) or int(controls_count) < 0:
        raise ValueError(f"controls_count muss eine Ganzzahl >= 0 sein (erhalten: {controls_count!r}).")
    controls_count = int(controls_count)
    if isinstance(dpi, bool) or not isinstance(dpi, (int, float)) or not math.isfinite(dpi) or dpi <= 0:
        raise ValueError(f"dpi muss eine endliche Zahl grösser als 0 sein (erhalten: {dpi}).")
    if main_matrix is not None and getattr(main_matrix, "ndim", None) != 2:
        raise ValueError("main_matrix muss eine 2D-Matrix sein.")
    # Ausgabepfad vor dem Laden/Plotten gegen Traversal absichern (Fail-fast, kein Figure-Leak)
    out_root = Path(output_dir).resolve()
    safe_img_name = Path(str(img_name)).name
    if not safe_img_name or safe_img_name in (".", ".."):
        raise ValueError(f"Ungültiger Ausgabedateiname: {img_name!r}")
    filename = (out_root / safe_img_name).resolve()
    if not filename.is_relative_to(out_root):
        raise ValueError(f"Ungültiger Ausgabepfad ausserhalb von {out_root}: {img_name!r}")
    out_root.mkdir(parents=True, exist_ok=True)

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

    # Hintergrundbild laden und anpassen
    img = None
    try:
        with Image.open(main_png) as loaded:
            rgb = loaded.convert("RGB")
            if main_matrix is not None:
                h, w = main_matrix.shape
                if rgb.size != (w, h):
                    print(f"Skaliere Bild von {rgb.size} → {(w, h)}")
                    rgb = rgb.resize((w, h), Image.NEAREST)
            img = np.asarray(rgb)
    except Exception as e:
        print(f"Hintergrundbild konnte nicht geladen werden: {e}")

    # Anzeige vorbereiten (mit try/finally gegen Figure-Leaks)
    fig, ax = plt.subplots(figsize=(6, 6))
    try:
        if img is not None:
            ax.imshow(img, origin="upper")
        elif main_matrix is not None:
            ax.imshow(np.zeros((main_matrix.shape[0], main_matrix.shape[1], 3), dtype=np.uint8), origin="upper")
        else:
            ax.imshow(np.zeros((10, 10, 3), dtype=np.uint8), origin="upper")

        ax.grid(color="gray", linewidth=0.3)
        ax.set_aspect("equal")

        # Gesamtpfad plotten
        if single_path:
            xs, ys = zip(*single_path)
            ax.plot(ys, xs, "-r", linewidth=2, label="gesamter Weg")
            ax.scatter(ys[0],  xs[0],  c="lime", s=100, marker="o", label="Start")
            ax.scatter(ys[-1], xs[-1], c="red",  s=120, marker="*", label="Ziel")

        # Titel, Legende, Layout
        ax.set_title("Alle Kontrollpunkte")
        if single_path:
            ax.legend(loc="upper right", fontsize="small")
        fig.tight_layout()
        fig.savefig(filename, format="png", dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)