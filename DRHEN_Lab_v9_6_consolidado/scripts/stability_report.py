#!/usr/bin/env python3
"""Métricas de estabilidad a partir de learning_curve.csv y per_run.csv.

Por tarea y arquitectura:
  pico         mejor punto de la curva de evaluación congelada (media entre semillas)
  final        último punto de la curva
  caida        pico - final de cada semilla (media); mide cuánto se olvida
  olvidos      semillas que caen más de 20 pp desde su pico
  peor_semilla menor éxito en la evaluación final limpia (per_run.csv)

Uso:
    python scripts/stability_report.py reports/arch_lab_step3 [--tasks temporal_order,temporal_interval]
"""
import argparse
import collections
import csv
import os
import statistics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report_dir")
    parser.add_argument("--tasks", default="")
    args = parser.parse_args()

    curves = collections.defaultdict(list)
    with open(os.path.join(args.report_dir, "learning_curve.csv"), newline="") as f:
        for r in csv.DictReader(f):
            curves[(r["task"], r["architecture"], r["seed"])].append((int(r["episode"]), float(r["eval_clean_success"])))
    finals = collections.defaultdict(list)
    with open(os.path.join(args.report_dir, "per_run.csv"), newline="") as f:
        for r in csv.DictReader(f):
            finals[(r["task"], r["architecture"])].append(float(r["eval_clean_success"]))

    wanted = set(filter(None, args.tasks.split(",")))
    groups = collections.defaultdict(list)
    for (task, arch, seed), points in curves.items():
        if wanted and task not in wanted:
            continue
        points.sort()
        values = [v for _, v in points[1:]]  # sin el punto inicial (antes de entrenar)
        if values:
            groups[(task, arch)].append((max(values), values[-1]))

    rows = []
    for (task, arch), per_seed in sorted(groups.items()):
        drops = [p - fnl for p, fnl in per_seed]
        rows.append({
            "task": task, "architecture": arch,
            "pico": f"{100 * statistics.mean(p for p, _ in per_seed):.1f}",
            "final": f"{100 * statistics.mean(fnl for _, fnl in per_seed):.1f}",
            "caida": f"{100 * statistics.mean(drops):.1f}",
            "olvidos": f"{sum(d > 0.2 for d in drops)}/{len(drops)}",
            "eval_final": f"{100 * statistics.mean(finals[(task, arch)]):.1f}",
            "peor_semilla": f"{100 * min(finals[(task, arch)]):.1f}",
        })
    out = os.path.join(args.report_dir, "stability.csv")
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'tarea':18s} {'arquitectura':22s} {'pico':>6s} {'final':>6s} {'caída':>6s} {'olvidos':>8s} {'eval':>6s} {'peor':>6s}")
    for r in rows:
        print(f"{r['task']:18s} {r['architecture']:22s} {r['pico']:>6s} {r['final']:>6s} {r['caida']:>6s} "
              f"{r['olvidos']:>8s} {r['eval_final']:>6s} {r['peor_semilla']:>6s}")
    print(f"\nEscrito: {out}")


if __name__ == "__main__":
    main()
