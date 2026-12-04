# segment_matrices.py

# importieren der benötigten Bibliotheken
import math
import numpy as np


def generate_segment_matrices(main_matrix, control_coords, gradient=0.01, gradientStart=0.8):
    if isinstance(gradient, bool) or not isinstance(gradient, (int, float)) or not math.isfinite(gradient):
        raise ValueError(f"gradient muss eine endliche Zahl sein (erhalten: {gradient!r}).")
    if isinstance(gradientStart, bool) or not isinstance(gradientStart, (int, float)) or not math.isfinite(gradientStart):
        raise ValueError(f"gradientStart muss eine endliche Zahl sein (erhalten: {gradientStart!r}).")

    # Variable für alle Matrizen
    matrices = []

    base_matrix = np.asarray(main_matrix, dtype=float)
    if base_matrix.ndim != 2 or base_matrix.size == 0:
        raise ValueError("Basismatrix muss eine nicht-leere 2D-Matrix sein.")
    if not np.isfinite(base_matrix).all():
        raise ValueError("Basismatrix darf keine NaN- oder Inf-Werte enthalten.")
    height, width = base_matrix.shape

    normalized_coords = []
    for idx, coord in enumerate(control_coords):
        if isinstance(coord, (str, bytes)) or not hasattr(coord, "__len__") or len(coord) < 2:
            raise ValueError(f"Ungültige Koordinate #{idx}: {coord!r}")
        if (
            isinstance(coord[0], bool)
            or isinstance(coord[1], bool)
            or not isinstance(coord[0], (int, np.integer))
            or not isinstance(coord[1], (int, np.integer))
        ):
            raise ValueError(f"Ungültige Koordinate #{idx}: {coord!r}")
        row, col = int(coord[0]), int(coord[1])
        if not (0 <= row < height and 0 <= col < width):
            raise ValueError(
                f"Kontrollpunkt #{idx} ({row}, {col}) liegt ausserhalb der Matrix ({height}x{width})."
            )
        normalized_coords.append((row, col))

    ys = np.arange(height, dtype=float)[:, None]
    xs = np.arange(width, dtype=float)[None, :]

    # für jedes Start- und Endpunkt-Paar eine eigene Matrix erstellen
    for control_coord in range(len(normalized_coords) - 1):
        starting_point = normalized_coords[control_coord]
        finish_point = normalized_coords[control_coord + 1]
        if starting_point == finish_point:
            raise ValueError(
                f"Start- und Zielpunkt von Segment #{control_coord + 1} sind identisch: {starting_point}."
            )

        # Float-Kopie der Basismatrix (verhindert stille Integer-Abrundung)
        copy_matrix = base_matrix.copy()
        copy_matrix[starting_point[0], starting_point[1]] = -99.0
        copy_matrix[finish_point[0], finish_point[1]] = 1000.0

        finishY, finishX = finish_point

        # Gradienten vektorisiert anwenden (ausser Unpassierbar und Start/Ziel)
        modifiable = (copy_matrix != -99.0) & (copy_matrix != 1000.0) & (copy_matrix != -20.0)
        distance_to_finish = np.hypot(xs - finishX, ys - finishY)
        gradient_multiply = gradientStart + distance_to_finish * gradient
        copy_matrix[modifiable] *= gradient_multiply[modifiable]

        matrices.append(copy_matrix)

    return matrices

# Berechnen der Distanzen zwischen den Kontrollpunkten
def calculate_distances(control_coords):
    # Liste für die Distanzen initialisieren
    distances = []
    # Distanzen zwischen aufeinanderfolgenden Kontrollpunkten berechnen
    for i in range(len(control_coords) - 1):
        start = control_coords[i]
        finish = control_coords[i + 1]
        # Distanz berechnen
        distance = math.hypot(finish[0] - start[0], finish[1] - start[1])
        # Distanz zur Liste hinzufügen
        distances.append(distance)
    # Liste der Distanzen zurückgeben
    return distances