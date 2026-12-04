## Zweck und Überblick

Dieses Programm verarbeitet eine grosse SVG-Karte (z. B. OL-Karte) zu einer rasterisierten Umgebung, lässt dich Start/Ziel sowie Kontrollpunkte festlegen und trainiert danach einen einfachen Reinforcement-Learning-Agenten, der die Teilstrecken zwischen den Kontrollpunkten findet. Am Ende werden die gefundenen Wege visualisiert und gespeichert.

Der Ablauf in Kurzform:
- **SVG aufteilen**: Bedeutungsvolle Elemente aus der Eingabe-SVG extrahieren (`code/svgextractor.py`).
- **Gruppieren & normalisieren**: Extrahierte SVGs gemäss `filelist/filelist.toml` zu wertbasierten Gruppen kombinieren (`code/svgusagetool.py`).
- **Nach PNG konvertieren**: Alle kombinierten SVGs zu PNGs rendern (Inkscape) (`code/svgconverter.py`).
- **Raster erzeugen**: PNG-Stapel zu einer Matrix/CSV zusammenführen (`code/pngtocsv.py`).
- **Kontrollpunkte erfassen**: Start/Ziel und optionale Kontrollpunkte auswählen (`code/startandfinish.py`, `code/scancontrols.py`).
- **Segment-Matrizen**: Für jedes Segment (Kontrollpunkt→nächster) eine Matrix mit Gradienten erstellen (`code/segment_matrices.py`).
- **RL-Training**: Pro Segment einen Agenten trainieren (parallel) (`code/agenttrainer.py`, `code/reinforcementlearning.py`).
- **Resultate darstellen**: Einzelergebnisse und Gesamtweg plotten (`code/showresults.py`).


## Voraussetzungen

- **Betriebssystem**: Getestet unter Windows
- **Python**: 3.11+ (wegen `tomllib`)
- **Inkscape**: Muss installiert und im `PATH` auffindbar sein
- **Python-Pakete**: `beautifulsoup4`, `lxml`, `numpy`, `Pillow`, `matplotlib` (siehe `requirements.txt`)

Repository klonen:
```bash
git clone https://github.com/AlgoAdventurer/ol-routenwahl-ki.git
cd ol-routenwahl-ki
```

Installation (Beispiel):
```bash
python -m venv .venv
.venv\\Scripts\\pip install -r requirements.txt
```

Hinweis: `tkinter` wird nur für die interaktiven Dateidialoge genutzt (Lazy-Import) und ist bei der Standard-Python-Installation für Windows i. d. R. enthalten; der Headless-CLI-Modus (`--input`/`--output`/`--controls`/`--no-gui`) funktioniert komplett ohne `tkinter`.

Nutzung:
```bash
.venv\\Scripts\\Activate.ps1
python .\main.py
```

## Projektstruktur (wichtigste Dateien)

- `main.py`: Orchestriert den gesamten Ablauf (User-Dialoge, Pipeline, Training, Visualisierung)
- `code/__init__.py`: Initialisierung für die einzelnen Codeausschnitte
- `code/svgextractor.py`: Extrahiert sinnvolle SVG-Elemente (IDs), speichert pro Element eine eigene SVG
- `code/svgusagetool.py`: Kombiniert extrahierte SVGs zu logisch gruppierten SVGs (gemäss TOML)
- `code/svgconverter.py`: Konvertiert SVG→PNG via Inkscape (parallel)
- `code/pngtocsv.py`: Überlagert PNGs zu einer numerischen Karte (CSV/Matrix)
- `code/scancontrols.py`: Liest `filelist/controls.toml`, kopiert Start/Ziel/Restart und splittet Controls
- `code/startandfinish.py`: Interaktive Auswahl von Start/Ziel/Kontrollpunkten im Bild
- `code/segment_matrices.py`: Baut pro Segment eine Matrix mit Distanz-Gradient
- `code/agenttrainer.py` / `code/reinforcementlearning.py`: Parallelisiertes RL-Training je Segment
- `code/showresults.py`: Plots der Wege (je Segment und Gesamtweg)
- `filelist/filelist.toml`: Gruppierungsregeln (Zuordnung Dateinamenpräfix → Wert)
- `filelist/controls.toml`: Steuerdatei (welche SVG gehört zu Start/Finish/Controls/Numbers/...)


## Vorbereitung: TOML-Dateien

### `filelist/controls.toml`
Definiert, welche Dateien Start/Ziel/Restart/Controls/Numbers sind. Beispiel:
```toml
[files]
start.svg   = "start"
finish.svg  = "finish"
restart.svg = "restart"
controls.svg = "controls"
numbers.svg  = "numbers"
```

### `filelist/filelist.toml`
Ordnet extrahierte SVG-Dateien (aus `output_svgs`) gruppierenden Werten zu. Der Schlüssel muss mit einer führenden Zahl beginnen (z. B. `113.000_...`), die als Gruppierungswert verwendet wird:
```toml
[files]
"501.000" = -0.8   # Befestigte Fläche – Fläche + Randlinie
"501.001" = -0.8   # Befestigte Fläche – nur Fläche
"502.000" = -0.8   # Breite Straße / Autobahn
```

Diese Werte bestimmen später die Reihenfolge und den numerischen Beitrag in der Rastermatrix (siehe `code/pngtocsv.py`).


## Nutzung

1) Programm interaktiv starten (mit Dateidialogen):
```bash
python main.py
```

Alternativ komplett headless per CLI (ohne Tkinter/GUI-Fenster, reproduzierbar mit `--seed`):
```bash
python main.py --input karte.svg --output ./out --controls "0,0;10,15;25,30" --dpi 60 --train-cycles 50000 --seed 42 --no-gui
```

2) Dialoge befolgen:
- Eingabe-SVG wählen (die grosse Karte).
- Ziel-Ordner wählen (dort wird ein Unterordner `temp` erzeugt, falls nicht vorhanden).

3) Pipeline (automatisch durch `main.py`):
- Extraktion einzelner Objekte aus der SVG → `temp/output_svgs`
- Gruppieren/Normalisieren gemäss `filelist/filelist.toml` → `temp/combined_svgs`
- SVG→PNG-Konvertierung (Inkscape) → `temp/output_pngs`
- PNG-Stack zu `main_map.csv` (Matrix) → `temp/main_map.csv`
- Hauptbild in voller Auflösung → `temp/main_image.png`
- Start/Ziel/Kontrollpunkte im Bild anklicken
- Erzeuge Segment-Matrizen (mit Gradient in Richtung Ziel)
- RL-Training pro Segment (parallel)
- Ergebnisplots pro Segment und Gesamtpfad speichern

4) Interaktion: Kontrollpunkte auswählen
- Zuerst Start, dann wahlweise mehrere Kontrollpunkte, zuletzt Ziel.
- Schliessen oder Button „Fertig“, um die Auswahl zu beenden.


## Ausgaben & Ergebnisse

- `temp/` (wird im gewählten Ausgabeordner angelegt):
  - `output_svgs/`: Einzel-SVGs je extrahiertem Element
  - `combined_svgs/`: gruppierte SVGs (ein SVG pro Wert)
  - `output_pngs/`: gerenderte PNGs
  - `main_image.png`: gerendertes Hintergrundbild
  - `main_map.csv`: Matrix der Karte
  - `control_#.npy`: Q-Matrizen pro Segment
  - `path_control_#_random.npy` / `path_control_#_optimal.npy`: Pfade

- Ausgabeordner:
  - `control_#_random.png` / `control_#_optimal.png` / `control_#_failed.png`: Plot je Segment
  - `all_controls.png`: Gesamtweg über alle Segmente


## Parameter (in `main.py`)

- **dpi**: Basis-DPI für PNG-Export (Standard: 60)
- **scale_factor**: Skaliert Anzeige/Resultate (Standard: 3)
- **var_epsilon**: Explorationsrate des RL-Agenten (Standard: 0.15)
- **var_gamma**: Diskontfaktor zukünftiger Belohnungen (Standard: 1)
- **trainCycles**: Basistrainingszyklen pro Matrix, skaliert mit Distanz (Standard: 300000)
- **gradient / gradientStart**: Stärke/Startwert für Distanz-Gradient in Segment-Matrizen (Standard: 0.05/0.8)
- **distance_multiplier**: Zusatzgewicht für diagonale Schritte (Standard: 1.03)
- **num_processes**: Anzahl Prozesse (Standard: CPU-Kerne)
- **create_temp_dir**: Ob `temp` automatisch im Ausgabeordner angelegt wird


## Tests & Entwicklung

Die automatisierte Testsuite (`tests/test_security_and_bugs.py`) prüft alle Pipeline-Stufen inklusive Sicherheit (XXE/DOCTYPE-Schutz, Path-Traversal), RL-Zyklenerkennung und End-to-End-Ablauf ohne Inkscape/Tk:

```bash
python -m pytest -p no:debugging -v
```

> **Architektur-Hinweis (`code/`-Ordner):** Der Paketordner `code/` überschattet das gleichnamige Python-Standardbibliotheksmodul `code`, das u. a. vom `pytest`-Debugging-Plugin genutzt wird. Deshalb muss `pytest` im Projektstamm mit `-p no:debugging` gestartet werden (eine Umbenennung des Ordners wäre ein Breaking Change für bestehende Importe).


## Tipps & Fehlerbehebung

- Inkscape muss installiert und über `inkscape` (oder Standardpfad) auffindbar sein. Falls nicht gefunden, prüfe die Installation/`PATH`.
- Achte darauf, dass die Schlüsselnamen in `filelist/filelist.toml` mit einer führenden Zahl (z. B. `113.000`) beginnen; sie wird als Gruppierungswert verwendet.
- Bei leeren PNG-Ordnern oder nicht parsbaren SVGs prüfen: Extraktion erfolgreich? TOML-Zuordnungen korrekt? XML valide?


## Nutzung von KI-Tools

Einige Codeabschnitte in diesem Repository wurden mit Unterstützung von **ChatGPT o4-mini** generiert.  
Die Prompts wurden jeweils so formuliert, dass sie den spezifischen Anforderungen des Projekts entsprechen.  
Kleinere Anpassungen und Erweiterungen wurden eigenständig vorgenommen.  

### Übersicht der generierten Skripte

1. **SVG-Extraktion**  
   Python-Skript zur Extraktion von Elementen mit `id`-Attribut aus einer SVG-Datei, Generierung separater SVG-Dateien für jedes relevante Element.  

2. **SVG-Kombination**  
   Python-Skript zum Zusammenführen mehrerer SVG-Dateien in Gruppen gemäss einer `toml`-Datei.  

3. **SVG-Konvertierung**  
   Python-Skript zur parallelen Umwandlung von SVG-Dateien in PNG mithilfe von Inkscape.  

4. **Kontrollpunkt-Auftrennung**  
   Python-Skript zur Erkennung und Aufteilung von Kontrollkreisen in Einzeldarstellungen gemäss `controls.toml`.  

5. **Interaktive Auswahl**  
   Python-Skript zur interaktiven Auswahl von Start-, Ziel- und Kontrollpunkten in einem PNG-Bild mittels Klicks.  

6. **PNG-Zusammenführung**  
   Python-Skript zur Kombination mehrerer PNG-Dateien in eine CSV-Matrix.  

---

### Dokumentation der Prompts

Zur Nachvollziehbarkeit sind die verwendeten Prompts hier dokumentiert:

- **SVG-Extraktion (07.07.2025):** Erstelle ein Python-Skript, das eine SVG-Datei einliest und alle darin enthaltenen Elemente mit einem `id`-Attribut extrahiert. Jedes Element soll in eine eigene neue SVG-Datei geschrieben werden, wobei der SVG-Header erhalten bleibt. Verwende BeautifulSoup zum Parsen und filtere irrelevante IDs.  

- **SVG-Kombination (09.07.2025):** Erstelle ein Python-Skript, das mehrere SVG-Dateien gruppiert und kombiniert. Die Gruppierung erfolgt anhand eines numerischen Präfixes im Dateinamen. Attribute aus `<g>`-Elementen werden rekursiv auf Kind-Elemente übertragen.  

- **SVG-Konvertierung (08.08.2025):** Erstelle ein Python-Skript, das alle SVG-Dateien in einem Verzeichnis parallel in PNG-Dateien konvertiert. Nutze dazu Inkscape und multiprocessing.  

- **Kontrollpunkt-Auftrennung (06.08.2025):** Erstelle ein Python-Skript, das SVG-Dateien gemäss einer `controls.toml`-Datei verarbeitet. Kontrollkreise werden in Einzeldarstellungen aufgeteilt und separat gespeichert.  

- **Interaktive Auswahl (07.08.2025):** Erstelle ein Python-Skript, das es erlaubt, per Mausklick Startpunkt, Zielpunkt und Kontrollpunkte in einem PNG-Bild auszuwählen. Nutze matplotlib und PIL.  

- **PNG-Zusammenführung (08.08.2025):** Erstelle ein Python-Skript, das mehrere PNG-Dateien mit numerischen Dateinamen in ein einziges 2D-Numpy-Array kombiniert und als CSV speichert.  



## Lizenz

Dieses Projekt ist Teil einer Maturaarbeit. Nutzung zu Forschungs-/Lernzwecken ist unter Angabe des Autors erwünscht; kläre Rechte an genutzten Karten/SVGs separat.
