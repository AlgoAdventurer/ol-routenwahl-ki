# startandfinish.py

# importieren der nötigen Bibliotheken
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

# Funktion für Klick-Auswahl des Start- und Zielpunktes
def select_point(png_path, matrix, label="Start"):
    if getattr(matrix, "ndim", None) != 2 or matrix.shape[0] <= 0 or matrix.shape[1] <= 0:
        raise ValueError("Matrix für Punktauswahl muss eine nicht-leere 2D-Matrix sein.")
    h, w = matrix.shape
    with Image.open(png_path) as loaded:
        img = loaded.convert("RGB").resize((w, h), Image.NEAREST)

    coords = []
    done = {'value': False}

    fig, ax = plt.subplots()
    try:
        def onclick(event):
            if event.inaxes == ax and not done['value']:
                if event.xdata is not None and event.ydata is not None:
                    done['value'] = True
                    x = min(max(int(round(event.ydata)), 0), h - 1)
                    y = min(max(int(round(event.xdata)), 0), w - 1)
                    print(f"{label} gewählt: ({x}, {y})")
                    coords.append((x, y))
                    plt.pause(0.1)
                    plt.close(fig)

        def on_done(event):
            if not done['value']:
                print(f"{label} wurde übersprungen / Auswahl beendet.")
                done['value'] = True
                plt.close(fig)

        manager = plt.get_current_fig_manager()
        if manager is not None:
            try:
                # Für TkAgg-Backend (Standard)
                manager.window.state('zoomed')     # Windows: maximiert
            except Exception:
                try:
                    manager.full_screen_toggle()   # Alternative für andere Backends
                except Exception:
                    pass

        ax.imshow(img)
        ax.set_title(f"Klicke auf {label}")

        ax_button = fig.add_axes([0.8, 0.01, 0.1, 0.05])
        button = Button(ax_button, 'Fertig')
        button.on_clicked(on_done)

        fig.canvas.mpl_connect('button_press_event', onclick)
        plt.show()
    finally:
        plt.close(fig)

    if coords:
        return coords[0]
    else:
        return None
    
def select_controls(control_count, matrix, main_image):
    controls = []
    for i in range(control_count):
        if i == 0:
            print("Bitte wähle den Startpunkt aus:")
            control = select_point(main_image, matrix, label="Startpunkt")
        elif i != control_count - 1:
            print(f"Bitte wähle Kontrollpunkt {i} aus:")
            control = select_point(main_image, matrix, label=f"Kontrollpunkt {i}")
        else:
            print("Bitte wähle den Zielpunkt aus:")
            control = select_point(main_image, matrix, label="Zielpunkt")
        
        if control is None:
            print("Auswahl wurde vom Nutzer beendet.")
            break

        controls.append(control)
    
    return controls

def select_controls_freeform(matrix, main_image):
    controls = []
    idx = 0
    while True:
        if idx == 0:
            print("Bitte wähle den Startpunkt aus (oder 'Fertig' zum Beenden):")
            control = select_point(main_image, matrix, label="Startpunkt")
        else:
            print(f"Wähle weiteren Punkt (Kontrollpunkt/Ziel) {idx} oder 'Fertig':")
            control = select_point(main_image, matrix, label=f"Punkt {idx}")
        if control is None:
            print("Auswahl beendet.")
            break
        controls.append(control)
        idx += 1
    return controls