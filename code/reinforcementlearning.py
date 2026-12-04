# Importieren der benötigten Bibliotheken
import math
import re
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image


def _sanitize_control_name(control_number) -> str:
    raw = str(control_number).strip()
    if not raw or raw in (".", ".."):
        raise ValueError(f"Ungültiger Kontrollpunkt-Name: {control_number!r}")
    name = Path(raw).name
    if not name or name in (".", ".."):
        raise ValueError(f"Ungültiger Kontrollpunkt-Name: {control_number!r}")
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).replace("..", "_").strip(" .")
    if not cleaned:
        raise ValueError(f"Ungültiger Kontrollpunkt-Name: {control_number!r}")
    return cleaned


def _safe_child_path(base_dir, filename: str) -> Path:
    base_resolved = Path(base_dir).resolve()
    base_resolved.mkdir(parents=True, exist_ok=True)
    target = (base_resolved / filename).resolve()
    if not target.is_relative_to(base_resolved):
        raise ValueError(f"Ungültiger Zielpfad ausserhalb von {base_resolved}: {filename!r}")
    return target

_ACTION_DELTAS = (
    (-1, 0),   # 0: Norden
    (0, 1),    # 1: Osten
    (1, 0),    # 2: Süden
    (0, -1),   # 3: Westen
    (-1, 1),   # 4: Nordosten
    (1, 1),    # 5: Südosten
    (1, -1),   # 6: Südwesten
    (-1, -1),  # 7: Nordwesten
)


# Initialisierung der Umgebung
class Environment:
    # initialisieren der Instanzen
    def __init__(self, input_matrix):
        # Matrix für die Umgebung
        mat = np.asarray(input_matrix, dtype=float)
        if mat.ndim != 2 or mat.size == 0:
            raise ValueError("Eingabematrix muss eine nicht-leere 2D-Matrix sein.")
        if not np.all(np.isfinite(mat)):
            raise ValueError("Eingabematrix darf kein NaN oder Inf enthalten.")
        self.envMatrix = mat

        # Startpunkt in der Matrix suchen
        start_xs, start_ys = np.where(self.envMatrix == -99)
        if len(start_xs) == 0:
            raise ValueError("Kein Startpunkt (-99) in der Eingabematrix gefunden.")
        self.StartX, self.StartY = int(start_xs[0]), int(start_ys[0])

        self.runnerX = self.StartX
        self.runnerY = self.StartY

        self.envHeight = self.envMatrix.shape[0] - 1
        self.envWidth = self.envMatrix.shape[1] - 1
    
    # Funktion um den Hund an den Start zurückzusetzen
    def setRunner(self):
        self.runnerX = self.StartX
        self.runnerY = self.StartY
    
    # Funktion, um Agenten zu bewegen
    def move(self, a, lastRunnerX, lastRunnerY):
        action = int(a)
        if action < 0 or action >= len(_ACTION_DELTAS):
            raise ValueError(f"Ungültige Aktion: {a!r} (erwartet 0..7)")
        dx, dy = _ACTION_DELTAS[action]
        nx = self.runnerX + dx
        ny = self.runnerY + dy

        # überprüfen, ob angepeiltes Feld gültig ist
        if ny > self.envWidth or ny < 0 or nx > self.envHeight or nx < 0 or self.envMatrix[nx, ny] == -20:
            # auf einem Feld, das nicht in der Matrix ist, oder auf einem Feld, welches nicht passierbar ist
            self.runnerX = lastRunnerX
            self.runnerY = lastRunnerY
            return -20.0

        # ansonsten wird der Wert des Feldes ausgelesen
        self.runnerX = nx
        self.runnerY = ny
        return float(self.envMatrix[nx, ny])
    
    # übermittlung der aktuellen Koordinaten
    def sensors(self):
        return (self.runnerX, self.runnerY)
    

# initialisieren des Agenten, der die optimale Strategie finden sollte
class Agent:
    def __init__(self, envMatrix, var_epsilon, distance_multiplier):
        if isinstance(var_epsilon, bool) or not math.isfinite(float(var_epsilon)):
            raise ValueError(f"var_epsilon muss eine endliche Zahl sein (erhalten: {var_epsilon!r}).")
        if isinstance(distance_multiplier, bool) or not math.isfinite(float(distance_multiplier)) or float(distance_multiplier) <= 0:
            raise ValueError(f"distance_multiplier muss grösser als 0 sein (erhalten: {distance_multiplier!r}).")
        # definieren der Matrix für die Q-Werte inklusive aller Aktionen a (Grösse der Matrix ist Höhe*Breite*Anzahl Aktionen) (Höhe und Breite stammen aus Umgebungsmatrix)
        self.env = envMatrix
        self.distance_multiplier = float(distance_multiplier)
        self.hatQ = np.zeros((self.env.envMatrix.shape[0], self.env.envMatrix.shape[1], 8))
        self.var_epsilon = float(var_epsilon)
    
    # Aktion auswählen
    def chooseAction(self, x, y):
        # wenn Zufallszahl kleiner als Epsilon ist, wähle zufällige Aktion
        if np.random.random() < self.var_epsilon:
            a = int(np.random.randint(8))
        # ansonsten wähle nach Vorwissen beste Aktion
        else:
            localQ = self.hatQ[x, y]
            a = int(np.argmax(localQ))
        return a
    
    # Funktion, um den Agenten zu trainieren
    def learn(self, var_gamma, trainCycles):
        if isinstance(var_gamma, bool) or not isinstance(var_gamma, (int, float, np.number)) or not math.isfinite(float(var_gamma)):
            raise ValueError(f"var_gamma muss eine endliche Zahl sein (erhalten: {var_gamma!r}).")
        if isinstance(trainCycles, bool) or not isinstance(trainCycles, (int, np.integer)) or int(trainCycles) < 0:
            raise ValueError(f"trainCycles muss eine Ganzzahl >= 0 sein (erhalten: {trainCycles!r}).")
        cycles = int(trainCycles)
        if cycles == 0:
            return
        gamma = float(var_gamma)
        env = self.env
        hatQ = self.hatQ
        dist_mult = self.distance_multiplier

        # Schneller In-Memory-Pfad ohne NumPy-Skalar-Indexierung (identische Q-Update-Semantik)
        if type(env) is Environment and type(self).chooseAction is Agent.chooseAction:
            h, w = env.envMatrix.shape
            env_flat = env.envMatrix.ravel().tolist()
            q_flat = hatQ.ravel().tolist()
            start_x, start_y = env.StartX, env.StartY
            x, y = env.runnerX, env.runnerY
            eps = self.var_epsilon
            dxs = (-1, 0, 1, 0, -1, 1, 1, -1)
            dys = (0, 1, 0, -1, 1, 1, -1, -1)
            chunk_size = 16384
            rem = cycles
            while rem > 0:
                n = chunk_size if rem > chunk_size else rem
                rem -= n
                if eps > 0.0:
                    rands = np.random.random(n).tolist()
                    rand_acts = np.random.randint(8, size=n).tolist()
                else:
                    rands = None
                    rand_acts = None
                for i in range(n):
                    base = (x * w + y) * 8
                    if rands is not None and rands[i] < eps:
                        a = rand_acts[i]
                    else:
                        best_a = 0
                        best_v = q_flat[base]
                        v = q_flat[base + 1]
                        if v > best_v:
                            best_v = v
                            best_a = 1
                        v = q_flat[base + 2]
                        if v > best_v:
                            best_v = v
                            best_a = 2
                        v = q_flat[base + 3]
                        if v > best_v:
                            best_v = v
                            best_a = 3
                        v = q_flat[base + 4]
                        if v > best_v:
                            best_v = v
                            best_a = 4
                        v = q_flat[base + 5]
                        if v > best_v:
                            best_v = v
                            best_a = 5
                        v = q_flat[base + 6]
                        if v > best_v:
                            best_v = v
                            best_a = 6
                        v = q_flat[base + 7]
                        if v > best_v:
                            best_v = v
                            best_a = 7
                        a = best_a

                    nx = x + dxs[a]
                    ny = y + dys[a]
                    if 0 <= nx < h and 0 <= ny < w:
                        r = env_flat[nx * w + ny]
                        if r == -20.0:
                            nx, ny = x, y
                    else:
                        r = -20.0
                        nx, ny = x, y

                    if r == 1000.0:
                        # Terminaler Zielzustand: kein diskontierter Folgezustand
                        q_flat[base + a] = 1000.0
                        x, y = start_x, start_y
                    else:
                        nbase = (nx * w + ny) * 8
                        mv = q_flat[nbase]
                        v = q_flat[nbase + 1]
                        if v > mv:
                            mv = v
                        v = q_flat[nbase + 2]
                        if v > mv:
                            mv = v
                        v = q_flat[nbase + 3]
                        if v > mv:
                            mv = v
                        v = q_flat[nbase + 4]
                        if v > mv:
                            mv = v
                        v = q_flat[nbase + 5]
                        if v > mv:
                            mv = v
                        v = q_flat[nbase + 6]
                        if v > mv:
                            mv = v
                        v = q_flat[nbase + 7]
                        if v > mv:
                            mv = v
                        if a >= 4 and r < 0.0:
                            # Diagonale Bewegungskosten mit dem Distanzmultiplikator gewichten
                            q_flat[base + a] = dist_mult * r + gamma * mv
                        else:
                            # Gerade Richtung ohne Distanzmultiplikator
                            q_flat[base + a] = r + gamma * mv
                        x, y = nx, ny

            env.runnerX, env.runnerY = x, y
            hatQ[:] = np.asarray(q_flat, dtype=hatQ.dtype).reshape(h, w, 8)
            return

        choose_action = self.chooseAction
        move = env.move
        sensors = env.sensors
        set_runner = env.setRunner

        # Generischer Fallback für Subklassen/Mocks
        for _ in range(cycles):
            x, y = sensors()
            a = choose_action(x, y)
            r = move(a, x, y)
            xN, yN = sensors()
            if r == 1000:
                hatQ[x, y, a] = r
                set_runner()
            else:
                max_next_q = float(hatQ[xN, yN].max())
                if a >= 4 and r < 0:
                    hatQ[x, y, a] = dist_mult * r + gamma * max_next_q
                else:
                    hatQ[x, y, a] = r + gamma * max_next_q
    
    # Funktion um zu sehen, wie gut der Agent trainiert wurde
    def show(self, control_number, temp_dir, output_dir, background_path=None, israndom="yes", max_steps=40000, dpi=300):
        if isinstance(max_steps, bool) or not isinstance(max_steps, (int, np.integer)) or int(max_steps) <= 0:
            raise ValueError(f"max_steps muss eine Ganzzahl grösser als 0 sein (erhalten: {max_steps!r}).")
        if isinstance(dpi, bool) or not isinstance(dpi, (int, float, np.number)) or not math.isfinite(float(dpi)) or float(dpi) <= 0:
            raise ValueError(f"dpi muss eine endliche Zahl grösser als 0 sein (erhalten: {dpi!r}).")
        max_steps = int(max_steps)
        dpi = float(dpi)
        safe_name = _sanitize_control_name(control_number)
        image_stem = safe_name if safe_name.startswith("control_") else f"control_{safe_name}"

        # Speichere die Schritte, um diese anschliessend anzuzeigen
        self.env.setRunner()
        path = []
        steps = 0
        r = 0.0
        deterministic = (israndom == "no") or (self.var_epsilon <= 0)
        visited = set()
        cycle_detected = False

        while r != 1000 and steps < max_steps:
            steps += 1
            x, y = self.env.sensors()
            path.append((x, y))
            if deterministic:
                visited.add((x, y))
                a = int(np.argmax(self.hatQ[x, y]))
                r = self.env.move(a, x, y)
            else:
                r = self.env.move(self.chooseAction(x, y), x, y)

            if r != 1000 and deterministic and self.env.sensors() in visited:
                cycle_detected = True
                break

        path.append(self.env.sensors())

        # Abspeichern der Grafik vorbereiten (Pfad vor dem Zeichnen prüfen)
        if israndom == "yes" and r == 1000:
            random_suffix = "_random"
        elif israndom == "no" and r == 1000:
            random_suffix = "_optimal"
        else:
            random_suffix = "_failed"

        filename = _safe_child_path(output_dir, f"{image_stem}{random_suffix}.png")
        npy_name = f"path_{safe_name}{random_suffix}.npy"
        full_path = _safe_child_path(temp_dir, npy_name)

        h, w = self.env.envMatrix.shape
        img = np.zeros((h, w, 3), dtype=np.uint8)
        if not background_path:
            print("Kein Pfad für Hintergrundbild angegeben!")
        else:
            try:
                # Bild öffnen und in RGB konvertieren
                with Image.open(background_path) as loaded:
                    rgb = loaded.convert("RGB")
                    # Bild auf die richtige Grösse bringen
                    if rgb.size != (w, h):
                        print(f"Skaliere Bild von {rgb.size} → {(w, h)}")
                        rgb = rgb.resize((w, h), Image.NEAREST)
                    # Bild in numpy array umwandeln, damit es einfacher weiterverarbeitet und angezeigt werden kann
                    img = np.asarray(rgb)
            except Exception as e:
                print(f"Hintergrundbild konnte nicht geladen werden: {e}")

        # Anzeige (mit try/finally gegen Figure-Leaks)
        fig, ax = plt.subplots(figsize=(6, 6))
        try:
            # Eckpunkt des Bildes ist oben links und nicht unten links
            ax.imshow(img, origin="upper")

            # Raster anzeigen
            ax.grid(color="gray", linewidth=0.3)

            # keine Verzerrung im Bild
            ax.set_aspect("equal")

            # Pfad in zwei Listen trennen
            xs, ys = zip(*path)
            # Linie inklusive Legende in r (rot) ploten
            ax.plot(ys, xs, "-r", linewidth=2, label="gelaufener Weg")

            # Start und Ziel (erster und letzter Punkt) ploten
            ax.scatter(ys[0],  xs[0],  c="lime", s=100, marker="o", label="Start")
            ax.scatter(ys[-1], xs[-1], c="red",  s=120, marker="*", label="Ziel")

            # Den Titel anzeigen (Weglänge und letzte Belohnung (optimal 1000))
            cycle_note = " (Zyklus abgebrochen)" if cycle_detected else ""
            ax.set_title(f"Weglänge: {len(path)-1} Schritte   letzte Belohnung: {r}{cycle_note}")
            # Legende oben rechts einblenden
            ax.legend(loc="upper right", fontsize="small")
            # ganze Grafik, ohne Teile die abgeschnitten werden
            fig.tight_layout()
            fig.savefig(
                filename,
                format="png",
                dpi=dpi,               # Auflösung in DPI
                bbox_inches="tight"    # schneidet überflüssigen Rand ab
            )
        finally:
            plt.close(fig)  # Schliesst die Grafik sicher auch im Fehlerfall

        # abspeichern des Pfades als npy-Datei
        try:
            np.save(full_path, path)
            print("Pfad gespeichert unter:", full_path)
        except Exception as e:
            print("Fehler beim Speichern des Pfades:", e)

    

# initialisieren des Programmes
def train_agent(input_matrix, var_epsilon, var_gamma, trainCycles, temp_dir, output_dir, main_png, control_number, distance_multiplier, plot_dpi=300):
    if isinstance(plot_dpi, bool) or not isinstance(plot_dpi, (int, float, np.number)) or not math.isfinite(float(plot_dpi)) or float(plot_dpi) <= 0:
        raise ValueError(f"plot_dpi muss eine endliche Zahl grösser als 0 sein (erhalten: {plot_dpi!r}).")
    safe_name = _sanitize_control_name(control_number)
    # erstellen der Umgebung
    myenv = Environment(input_matrix)
    # Agent mit der Umgebung initialisieren
    runner_agent = Agent(myenv, var_epsilon, distance_multiplier)
    # Agenten trainieren
    runner_agent.learn(var_gamma, trainCycles)

    full_path = _safe_child_path(temp_dir, f"{safe_name}.npy")

    # Speichern der Q-Matrix
    try:
        np.save(full_path, runner_agent.hatQ)
        print("Q-Matrix gespeichert unter:", full_path)
    except Exception as e:
        print("Fehler beim Speichern:", e)

    # Trainingsresultate anzeigen
    runner_agent.show(safe_name, temp_dir, output_dir, background_path=main_png, israndom="yes", dpi=plot_dpi)
    runner_agent.show(safe_name, temp_dir, output_dir, background_path=main_png, israndom="no", dpi=plot_dpi)