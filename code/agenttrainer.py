import math
from multiprocessing import Pool, cpu_count
import numpy as np
import code.reinforcementlearning as rl


# Hilfsfunktion muss ganz oben im Modul stehen
def _train_single_agent(task):
    worker_seed = None
    if len(task) == 11:
        idx, matrix, var_epsilon, var_gamma, cycles_spec, temp_dir, output_dir, main_png, distance_multiplier, plot_dpi, worker_seed = task
    elif len(task) == 10:
        idx, matrix, var_epsilon, var_gamma, cycles_spec, temp_dir, output_dir, main_png, distance_multiplier, plot_dpi = task
    else:
        idx, matrix, var_epsilon, var_gamma, cycles_spec, temp_dir, output_dir, main_png, distance_multiplier = task
        plot_dpi = 300
    if worker_seed is not None:
        np.random.seed(int(worker_seed))
    cycles = int(cycles_spec[idx]) if isinstance(cycles_spec, (list, tuple)) else int(cycles_spec)
    control_number = f"control_{idx + 1}"
    # Anzeige, welcher Prozess welchen Agenten trainiert
    print(f"[Worker {idx+1}] Starte Training …")
    # Training des Agenten für die gegebene Matrix
    rl.train_agent(
        matrix,
        var_epsilon,
        var_gamma,
        cycles,
        temp_dir,
        output_dir,
        main_png,
        control_number,
        distance_multiplier,
        plot_dpi=plot_dpi,
    )
    # Rückgabe des Index und der Kontrollpunktnummer für die Fortschrittsanzeige
    return {"idx": idx, "control": control_number}


def train_all_agents(matrices, var_epsilon, var_gamma, trainCycles,
                     temp_dir, output_dir, main_png, distance_multiplier, num_processes=None, plot_dpi=300, seed=None):
    if isinstance(plot_dpi, bool) or not isinstance(plot_dpi, (int, float)) or not math.isfinite(plot_dpi) or plot_dpi <= 0:
        raise ValueError(f"plot_dpi muss eine endliche Zahl grösser als 0 sein (erhalten: {plot_dpi}).")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int) or not (0 <= seed < 2**32):
            raise ValueError(f"seed muss eine Ganzzahl zwischen 0 und {2**32 - 1} sein (erhalten: {seed!r}).")
    # Anzahl der Matrizen bestimmen
    total = len(matrices)
    if total == 0:
        print("Keine Matrizen zum Trainieren vorhanden.")
        return []

    if len(trainCycles) < total:
        raise ValueError(
            f"Zu wenige Trainingszyklen ({len(trainCycles)}) für {total} Matrizen angegeben."
        )

    cycles_per_matrix = []
    for i in range(total):
        raw_c = trainCycles[i]
        if isinstance(raw_c, bool) or not isinstance(raw_c, (int, float)) or not math.isfinite(raw_c) or raw_c < 0:
            raise ValueError(f"Trainingszyklen müssen endliche Zahlen >= 0 sein (erhalten: {raw_c}).")
        cycles_per_matrix.append(int(raw_c))

    requested = num_processes if num_processes is not None else cpu_count()
    if isinstance(requested, bool) or not isinstance(requested, int):
        raise ValueError(f"num_processes muss eine Ganzzahl sein (erhalten: {requested}).")
    process_count = min(max(1, requested), total)
    print(f"Starte Training von {total} Matrizen auf {process_count} Prozessen…")

    # Erstellen der Aufgabenliste für die Pool-Worker (inkl. deterministischem Worker-Seed)
    tasks = [
        (
            i,
            matrices[i],
            var_epsilon,
            var_gamma,
            cycles_per_matrix[i],
            temp_dir,
            output_dir,
            main_png,
            distance_multiplier,
            plot_dpi,
            (seed + i) % (2**32) if seed is not None else None,
        )
        for i in range(total)
    ]

    # Verfolgen der abgeschlossenen Aufgaben
    completed = set()
    results = []

    def _record(result):
        results.append(result)
        completed.add(result["idx"])
        done_list = ", ".join(f"#{i+1}" for i in sorted(completed))
        count_done = len(completed)
        print(f"Fertig: Matrix #{result['idx']+1} ({result['control']})")
        print(f"Bereits erledigt ({count_done}/{total}): {done_list}")

    if process_count == 1:
        for task in tasks:
            _record(_train_single_agent(task))
    else:
        with Pool(processes=process_count) as pool:
            for result in pool.imap_unordered(_train_single_agent, tasks):
                _record(result)

    return results