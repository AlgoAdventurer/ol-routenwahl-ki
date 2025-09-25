# segment_matrices.py

# importieren der benötigten Bibliotheken
import math

def generate_segment_matrices(main_matrix, control_coords, gradient = 0.01, gradientStart = 0.8):

    # Variable für alle Matrizen
    matrices = []

    # definieren des Eingabeformats der Hauptmatrix
    height, width = main_matrix.shape

    # für jedes Start- und Endpunkt-Paar eine eigene Matrix erstellen
    for control_coord in range(len(control_coords) - 1):
        # Start- und Endpunkt festlegen
        starting_point = control_coords[control_coord]
        finish_point = control_coords[control_coord + 1]
        # Kopie der Basismatrix
        copy_matrix = main_matrix.copy()
        # Start- und Zielwerte setzen
        copy_matrix[starting_point[0], starting_point[1]] = -99
        copy_matrix[finish_point[0], finish_point[1]] = 1000

        
        finishY, finishX = finish_point

        # Gradienten anwenden (ausser Unpassierbar und Start/Ziel)
        for pixely in range(height):
            for pixelx in range(width):
                if copy_matrix[pixely, pixelx] not in [-99, 1000, -20]:
                    # Distanz zum Zielpunkt berechnen
                    distance_to_finish = math.hypot((pixelx - finishX), (pixely - finishY))
                    # Gradientenwert berechnen
                    gradient_multiply = gradientStart + distance_to_finish * gradient
                    # Wert in der Matrix anpassen
                    copy_matrix[pixely, pixelx] *= gradient_multiply
        # Matrix zur Liste hinzufügen
        matrices.append(copy_matrix)
    # Alle Matrizen zurückgeben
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