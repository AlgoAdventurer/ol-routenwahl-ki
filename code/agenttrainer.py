from multiprocessing import Pool
import code.reinforcementlearning as rl

# Hilfsfunktion muss ganz oben im Modul stehen
def _train_single_agent(task):
    idx, matrix, var_epsilon, var_gamma, trainCycles_per_matrix, temp_dir, output_dir, main_png, distance_multiplier = task
    control_number = f"control_{idx + 1}"
    # Anzeige, welcher Prozess welchen Agenten trainiert
    print(f"[Worker {idx+1}] Starte Training …")
    # Training des Agenten für die gegebene Matrix
    rl.train_agent(
        matrix,
        var_epsilon,
        var_gamma,
        trainCycles_per_matrix[idx],
        temp_dir,
        output_dir,
        main_png,
        control_number,
        distance_multiplier
    )
    # Rückgabe des Index und der Kontrollpunktnummer für die Fortschrittsanzeige
    return {"idx": idx, "control": control_number}

def train_all_agents(matrices, var_epsilon, var_gamma, trainCycles,
                     temp_dir, output_dir, main_png, distance_multiplier, num_processes=None):
    # Bestimmen der Anzahl der Prozesse
    process_count = num_processes
    # Anzahl der Matrizen bestimmen
    total = len(matrices)
    print(f"Starte Training von {total} Matrizen auf {process_count} Prozessen…")

    # Erstellen der Aufgabenliste für die Pool-Worker
    tasks = [
        (i, matrices[i], var_epsilon, var_gamma, trainCycles, temp_dir, output_dir, main_png, distance_multiplier)
        for i in range(total)
    ]

    # Verfolgen der abgeschlossenen Aufgaben
    completed = set()
    with Pool(processes=process_count) as pool:
        # Ergebnisse kommen in der Reihenfolge des Abschlusses
        for result in pool.imap_unordered(_train_single_agent, tasks):
            # Fortschrittsanzeige aktualisieren
            completed.add(result["idx"])
            done_list = ", ".join(f"#{i+1}" for i in sorted(completed))
            count_done = len(completed)
            # Anzeige des Fortschritts
            print(f"Fertig: Matrix #{result['idx']+1} ({result['control']})")
            print(f"Bereits erledigt ({count_done}/{total}): {done_list}")