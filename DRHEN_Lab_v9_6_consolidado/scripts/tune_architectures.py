#!/usr/bin/env python3
"""Ajuste con el mismo presupuesto para cada arquitectura (paso 1 de mejora).

Cada arquitectura prueba 6 configuraciones en semillas de calibración (101-102),
distintas de las de la comparación final (1-5). Se elige la configuración con
mejor éxito medio en evaluación limpia sobre un subconjunto fijo de tareas.

Uso:
    python scripts/tune_architectures.py --exe build/drhen_arch_lab --out reports/arch_lab_step1_tuning
"""
import argparse
import csv
import itertools
import os
import statistics
import subprocess
import sys

TASKS = "navigate,collect_return,and,xor,xor_and,temporal_order,temporal_interval"

SNN_GRID = [f"lr={lr},hz={hz}" for lr, hz in itertools.product([0.004, 0.008, 0.016], [5, 10])]
GRIDS = {
    "baseline": SNN_GRID,
    "binary_pulse": SNN_GRID,
    "delays_only": SNN_GRID,
    "first_spike_only": SNN_GRID,
    "temporal_pulse": SNN_GRID,
    "readout_plastic": [f"readout_lr={r},hz={hz}" for r, hz in itertools.product([0.003, 0.01, 0.03], [5, 10])],
    # Reservorio congelado: sin homeostasis ni plasticidad, solo importa la lectura.
    "readout_reservoir": [f"readout_lr={r}" for r in [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]],
    # Paso 2: lectura por tramos. Mismo presupuesto (6): tasa de la lectura x tramos.
    "readout_binned": [f"readout_lr={r},bins={b}" for r, b in itertools.product([0.003, 0.01], [4, 8, 16])],
    "readout_binned_delays": [f"readout_lr={r},bins={b}" for r, b in itertools.product([0.003, 0.01], [4, 8, 16])],
    # Paso 3: estabilización sobre readout_binned_delays (6 configuraciones cada una).
    "stab_entropy": [f"entropy={e},readout_lr={r}" for e, r in itertools.product([0.003, 0.01, 0.03], [0.003, 0.01])],
    "stab_lrdecay": [f"decay={d},readout_lr={r}" for d, r in itertools.product([300, 1000, 3000], [0.01, 0.03])],
    "stab_netanneal": [f"anneal={a},readout_lr={r}" for a, r in itertools.product([300, 1000, 3000], [0.003, 0.01])],
    "stab_all": [f"entropy={e},decay={t},anneal={t}" for e, t in itertools.product([0.01, 0.03], [300, 1000, 3000])],
    # Paso 4: e-prop con Adam (formulación original). 6 tasas.
    "eprop_symmetric": [f"eprop_lr={lr},eprop_adam=1" for lr in [0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003]],
    "eprop_sup_symmetric": [f"eprop_lr={lr},eprop_adam=1" for lr in [0.0001, 0.0003, 0.001, 0.003]],
    "eprop_sup_random": [f"eprop_lr={lr},eprop_adam=1" for lr in [0.0001, 0.0003, 0.001, 0.003]],
    "eprop_random": [f"eprop_lr={lr},eprop_adam=1" for lr in [0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003]],
    "ann_counts": [f"mlp_lr={lr},mlp_hidden={h}" for lr, h in itertools.product([0.0003, 0.001, 0.003], [32, 64])],
    "ann_raster": [f"mlp_lr={lr},mlp_hidden={h}" for lr, h in itertools.product([0.0003, 0.001, 0.003], [32, 64])],
}

# Paso 6 (lenguaje): 27 acciones y más episodios; las tasas de lectura y los decaimientos del
# resto de tareas (2 acciones) no sirven aquí. Se usan con --language.
LANG_GRIDS = {
    "ann_counts": [f"mlp_lr={lr},mlp_hidden={h}" for lr, h in itertools.product([0.001, 0.003, 0.01], [32, 64])],
    "ann_raster": [f"mlp_lr={lr},mlp_hidden={h}" for lr, h in itertools.product([0.001, 0.003, 0.01], [32, 64])],
    "stab_all": [f"readout_lr={r},decay={d},anneal={d}" for r, d in itertools.product([0.01, 0.03], [1000, 5000, 20000])],
    # Piso: la misma arquitectura con e-prop apagado (la red no aprende).
    "eprop_symmetric": [f"eprop_lr=0,readout_lr={r},decay={d}" for r, d in itertools.product([0.01, 0.03], [1000, 5000, 20000])],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--threads", default="2")
    parser.add_argument("--seeds", default="2", help="semillas de calibración (desde 101)")
    parser.add_argument("--tasks", default=TASKS)
    parser.add_argument("--archs", default=",".join(GRIDS))  # p. ej. --archs readout_binned
    parser.add_argument("--language", action="store_true", help="usa LANG_GRIDS (paso 6)")
    parser.add_argument("--decision-train", default=None)
    parser.add_argument("--decision-eval", default="100")
    args = parser.parse_args()
    GRIDS_USED = LANG_GRIDS if args.language else GRIDS
    os.makedirs(args.out, exist_ok=True)

    rows = []
    best = {}
    for arch in args.archs.split(","):
        scores = []
        for i, assignment in enumerate(GRIDS_USED[arch]):
            run_dir = os.path.join(args.out, f"{arch}_{i}")
            if not os.path.exists(os.path.join(run_dir, "aggregates.csv")):
                cmd = [args.exe, "--out", run_dir, "--archs", arch, "--tasks", args.tasks,
                       "--seeds", args.seeds, "--seed-start", "101", "--skill-eval", "40", "--decision-eval", args.decision_eval,
                       "--curve-eval", "0", "--no-noise", "--no-random", "--threads", args.threads,
                       "--arch-override", f"{arch}:{assignment}"]
                if args.decision_train:
                    cmd += ["--decision-train", args.decision_train]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            per_task = {}
            with open(os.path.join(run_dir, "aggregates.csv"), newline="") as f:
                for r in csv.DictReader(f):
                    if r["metric"] == "eval_clean_success":
                        per_task[r["task"]] = float(r["mean"])
            score = statistics.mean(per_task.values())
            scores.append((score, assignment))
            rows.append({"architecture": arch, "config": assignment, "score": f"{score:.4f}",
                         **{t: f"{v:.4f}" for t, v in per_task.items()}})
            print(f"{arch:18s} {assignment:28s} {100 * score:5.1f}", flush=True)
        best[arch] = max(scores, key=lambda s: s[0])

    with open(os.path.join(args.out, "tuning_results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(args.out, "best_overrides.txt"), "w") as f:
        for arch, (score, assignment) in best.items():
            f.write(f"{arch}:{assignment}\n")
    print("\nMejores configuraciones:")
    for arch, (score, assignment) in best.items():
        print(f"  {arch}:{assignment}  ({100 * score:.1f} %)")


if __name__ == "__main__":
    sys.exit(main())
