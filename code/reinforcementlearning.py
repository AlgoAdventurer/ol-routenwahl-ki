# Importieren der benötigten Bibliotheken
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

# Initialisierung der Umgebung
class Environment:
    # initialisieren der Instanzen
    def __init__(self, input_matrix):
        # Matrix für die Umgebung
        self.envMatrix = input_matrix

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
        if a == 0 : self.runnerX -= 1 # nach norden
        if a == 1 : self.runnerY += 1 # nach osten
        if a == 2 : self.runnerX += 1 # nach süden
        if a == 3 : self.runnerY -= 1 # nach westen
        if a == 4: # nach nordosten
            self.runnerX -= 1
            self.runnerY += 1
        if a == 5: # nach südosten
            self.runnerX += 1
            self.runnerY += 1
        if a == 6: # nach südwesten
            self.runnerX += 1
            self.runnerY -= 1
        if a == 7: # nach nordwesten
            self.runnerX -= 1
            self.runnerY -= 1

        # überprüfen, ob angepeiltes Feld gültig ist
        if self.runnerY > self.envWidth or self.runnerY < 0 or self.runnerX > self.envHeight or self.runnerX < 0 or self.envMatrix[self.runnerX, self.runnerY] == -20:
            # auf einem Feld, dass nicht in der Matrix ist, oder auf einem Feld, welches nicht passierbar ist
            r = -20

            self.runnerX = lastRunnerX
            self.runnerY = lastRunnerY
        else:
            # ansonsten wird der Wert des Feldes ausgelesen
            r = self.envMatrix[self.runnerX, self.runnerY]
        
        return(r)
    
    # übermittlung der aktuellen Koordinatenletzte Belohnung
    def sensors(self):
        return(self.runnerX, self.runnerY)
    

# initialisieren des Agenten, der die optimale Strategie finden sollte
class Agent:
    def __init__(self, envMatrix, var_epsilon, distance_multiplier):
        # definieren der Matrix für die Q-Werte inklusive aller Aktionen a (Grösse der Matrix ist Höhe*Breite*Anzahl Aktionen) (Höhe und Breite stammen aus Umgebungsmatrix)
        self.env = envMatrix
        self.distance_multiplier = distance_multiplier
        self.hatQ = np.zeros((self.env.envMatrix.shape[0], self.env.envMatrix.shape[1], 8))
        self.var_epsilon = var_epsilon
    
    # Aktion auswählen
    def chooseAction(self, x, y):
        # wenn Zufallszahl kleiner als Epsilon ist, wähle zufällige Aktion
        if np.random.random() < self.var_epsilon:
            a = np.random.randint(8)
        # ansonsten wähle nach Vorwissen beste Aktion
        else:
            localQ = self.hatQ[x, y, :]
            a = np.argmax(localQ)
        return(a)
    
    # Funktion, um den Agenten zu trainieren
    def learn(self, var_gamma, trainCycles):
        # Anzahl Trainingszyklen durchlaufen
        for i in range(trainCycles):
            # bekomme x und y von der Umgebung
            (x, y) = self.env.sensors()
            # wähle Aktion a nach Vorwissen oder zufällig
            a = self.chooseAction(x, y)
            # bekomme Belohnung von der ausgeführten Aktion
            r = self.env.move(a, x, y)

            # bekomme neuen Zustand
            (xN, yN) = self.env.sensors()
            # berechne anhand r und neuem Zustand Q-Wert für diese Aktion
            localQ = self.hatQ[xN, yN, :]

            if r == 1000:
                # Terminaler Zielzustand: kein diskontierter Folgezustand
                self.hatQ[x, y, a] = r
                self.env.setRunner()
            elif a >= 4 and r < 0:
                # Diagonale Bewegungskosten mit dem Distanzmultiplikator gewichten
                self.hatQ[x, y, a] = self.distance_multiplier * r + var_gamma * np.max(localQ)
            else:
                # Gerade Richtung ohne Distanzmultiplikator
                self.hatQ[x, y, a] = r + var_gamma * np.max(localQ)
    
    # Funktion um zu sehen, wie gut der Agent trainiert wurde
    def show(self, control_number, temp_dir, output_dir, background_path=None, israndom="yes"):
        # Speichere die Schritte, um diese anschliessend anzuzeigen
        self.env.setRunner()
        path = []
        steps = 0
        r = 0
        while r != 1000 and steps < 40000:
            steps += 1
            x, y = self.env.sensors()
            path.append((x, y))
            localQ = self.hatQ[x, y, :]
            if israndom == "no":
                a = np.argmax(localQ)
                r = self.env.move(a, x, y)
            else:
                r = self.env.move(self.chooseAction(x, y), x, y)
            
        path.append(self.env.sensors())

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

        # Anzeige
        # Grösse definieren
        plt.figure(figsize=(6, 6))

        # Eckpunkt des Bildes ist oben links und nicht unten links
        plt.imshow(img, origin="upper")

        # Raster anzeigen
        plt.grid(color="gray", linewidth=0.3)

        # keine Verzerrung im Bild
        plt.gca().set_aspect("equal")

        # Pfad in zwei Listen trennen
        xs, ys = zip(*path)
        # Linie inklusive Legende in r (rot) ploten
        plt.plot(ys, xs, "-r", linewidth=2, label="gelaufener Weg")

        # Start und Ziel (erster und letzter Punkt) ploten
        plt.scatter(ys[0],  xs[0],  c="lime", s=100, marker="o", label="Start")
        plt.scatter(ys[-1], xs[-1], c="red",  s=120, marker="*", label="Ziel")

        # Den Titel anzeigen (Weglänge und letzte Belohnung (optimal 1000))
        plt.title(f"Weglänge: {len(path)-1} Schritte   letzte Belohnung: {r}")
        # Legende oben rechts einblenden
        plt.legend(loc="upper right", fontsize="small")
        # ganze Grafik, ohne Teile die abgeschnitten werden
        plt.tight_layout()
        # Abspeichern der Grafik
        if israndom == "yes" and r == 1000:
            random_suffix = "_random"
        elif israndom == "no" and r == 1000:
            random_suffix = "_optimal"
        else:
            random_suffix = "_failed"
        
        safe_name = _sanitize_control_name(control_number)
        image_stem = safe_name if safe_name.startswith("control_") else f"control_{safe_name}"
        filename = _safe_child_path(output_dir, f"{image_stem}{random_suffix}.png")
        plt.savefig(
            filename,
            format="png",
            dpi=300,               # Auflösung in DPI
            bbox_inches="tight"    # schneidet überflüssigen Rand ab
        )
        # Grafik anzeigen
        # plt.show()

        plt.close()  # Schliesst die Grafik, um Speicher zu sparen

        # abspeichern des Pfades als npy-Datei
        npy_name = f"path_{safe_name}{random_suffix}.npy"
        full_path = _safe_child_path(temp_dir, npy_name)
        try:
            np.save(full_path, path)
            print("Pfad gespeichert unter:", full_path)
        except Exception as e:
            print("Fehler beim Speichern des Pfades:", e)

    

# initialisieren des Programmes
def train_agent(input_matrix, var_epsilon, var_gamma, trainCycles, temp_dir, output_dir, main_png, control_number, distance_multiplier):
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
    runner_agent.show(safe_name, temp_dir, output_dir, background_path=main_png, israndom="yes")
    runner_agent.show(safe_name, temp_dir, output_dir, background_path=main_png, israndom="no")