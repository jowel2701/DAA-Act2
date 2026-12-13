#!/usr/bin/env python3
"""Calcula métricas, tablas y figuras a partir de results/raw.json."""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.model import load_instance
from common.pareto import diversity_2d, hypervolume_2d, pareto_filter

ALGOS = ["exact_bb", "geo_heuristic", "metaheuristic"]
LABELS = {
    "exact_bb": "Exacto B&B",
    "geo_heuristic": "Geométrico",
    "metaheuristic": "Simulated annealing",
}
COLORS = {
    "exact_bb": "#1f4e79",
    "geo_heuristic": "#2e8b57",
    "metaheuristic": "#b35c00",
}


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    return statistics.mean(values), statistics.pstdev(values) if len(values) > 1 else 0.0


def main() -> None:
    raw = json.loads((ROOT / "results" / "raw.json").read_text(encoding="utf-8"))
    memory_path = ROOT / "results" / "memory.json"
    memory = {}
    if memory_path.exists():
        for row in json.loads(memory_path.read_text(encoding="utf-8")):
            memory[(row["instance"], row["algo"])] = row["peak_py_mb"]
    grouped: dict[str, list[dict]] = {}
    for run in raw:
        grouped.setdefault(run["instance"], []).append(run)

    summary: list[dict] = []
    instance_metrics: dict[str, dict] = {}
    best_routes: dict[tuple[str, str], dict] = {}

    for instance_name, runs in sorted(grouped.items()):
        all_solutions = [sol for run in runs for sol in run["archive"]]
        if not all_solutions:
            continue
        ideal = (min(s["distance"] for s in all_solutions), min(s["risk"] for s in all_solutions))
        nadir = (max(s["distance"] for s in all_solutions), max(s["risk"] for s in all_solutions))
        reference = (
            nadir[0] + max(1.0, 0.08 * (nadir[0] - ideal[0])),
            nadir[1] + max(0.10, 0.08 * (nadir[1] - ideal[1])),
        )
        instance_metrics[instance_name] = {
            "ideal": ideal,
            "nadir": nadir,
            "reference": reference,
        }
        for algo in ALGOS:
            algo_runs = [r for r in runs if r["algorithm"] == algo]
            if not algo_runs:
                continue
            for run in algo_runs:
                sols = run["archive"]
                area = max(1e-9, (reference[0] - ideal[0]) * (reference[1] - ideal[1]))
                run["hypervolume"] = (hypervolume_2d([(s["distance"], s["risk"]) for s in sols], reference) / area) if sols else 0.0
                run["diversity"] = diversity_2d([(s["distance"], s["risk"]) for s in sols], ideal, nadir) if sols else 0.0
                run["n_archive"] = len(sols)
                run["recharges_best"] = min((s["recharges"] for s in sols), default=0)
            times = [r["elapsed"] for r in algo_runs]
            mems = [memory.get((instance_name, algo), 0.0)]
            hvs = [r["hypervolume"] for r in algo_runs]
            divs = [r["diversity"] for r in algo_runs]
            rech = [r["recharges_best"] for r in algo_runs]
            arch = [r["n_archive"] for r in algo_runs]
            t_mean, t_std = mean_std(times)
            m_mean, m_std = mean_std(mems)
            h_mean, h_std = mean_std(hvs)
            d_mean, d_std = mean_std(divs)
            summary.append(
                {
                    "instance": instance_name,
                    "n": algo_runs[0]["n"],
                    "algo": algo,
                    "time_mean": t_mean,
                    "time_std": t_std,
                    "mem_mean": m_mean,
                    "mem_std": m_std,
                    "hv_mean": h_mean,
                    "hv_std": h_std,
                    "div_mean": d_mean,
                    "div_std": d_std,
                    "recharges_median": statistics.median(rech) if rech else 0,
                    "arch_mean": statistics.mean(arch) if arch else 0,
                    "complete_rate": statistics.mean(1.0 if r["complete"] else 0.0 for r in algo_runs),
                }
            )
            best = min(
                (s for r in algo_runs for s in r["archive"]),
                key=lambda s: s["distance"] + 8.0 * s["risk"] + 2.0 * s["recharges"],
                default=None,
            )
            if best is not None:
                best_routes[(instance_name, algo)] = best

    with (ROOT / "results" / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    (ROOT / "results" / "summary.json").write_text(
        json.dumps({"summary": summary, "instance_metrics": instance_metrics, "best_routes": {f"{k[0]}|{k[1]}": v for k, v in best_routes.items()}}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Figura 1: mapa de la instancia N=15 con las mejores rutas.
    inst = load_instance(ROOT / "instances" / "urban_n15.json")
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    for zone in inst.no_fly:
        xs = [p[0] for p in zone.vertices] + [zone.vertices[0][0]]
        ys = [p[1] for p in zone.vertices] + [zone.vertices[0][1]]
        ax.fill(xs, ys, color="#c0392b", alpha=0.22, edgecolor="#922b21", linewidth=0.8)
    for zone in inst.risk_zones:
        xs = [p[0] for p in zone.vertices] + [zone.vertices[0][0]]
        ys = [p[1] for p in zone.vertices] + [zone.vertices[0][1]]
        ax.fill(xs, ys, color="#e67e22", alpha=0.13, edgecolor="#ca6f1e", linewidth=0.6)
    for node in inst.nodes[1:]:
        ax.scatter(node.x, node.y, s=26 if not node.charge else 45, marker="o" if not node.charge else "s", color="#34495e", zorder=3)
    ax.scatter(inst.nodes[0].x, inst.nodes[0].y, s=95, marker="*", color="black", zorder=4, label="Hub")
    route_handles = []
    for algo in ALGOS:
        sol = best_routes.get((inst.name, algo))
        if not sol:
            continue
        route = [0, *sol["order"], 0]
        xs = [inst.nodes[v].x for v in route]
        ys = [inst.nodes[v].y for v in route]
        line, = ax.plot(xs, ys, color=COLORS[algo], linewidth=1.8, alpha=0.9, label=LABELS[algo])
        route_handles.append(line)
    ax.set_title("Instancia urbana N=15 y mejores rutas", fontsize=10)
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.18)
    zone_handles = [
        Patch(facecolor="#c0392b", alpha=0.22, edgecolor="#922b21", label="Zona no-fly"),
        Patch(facecolor="#e67e22", alpha=0.13, edgecolor="#ca6f1e", label="Zona de riesgo"),
    ]
    ax.legend(handles=zone_handles + route_handles, fontsize=6.5, loc="upper left", frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "fig_map.png", dpi=220)
    plt.close(fig)

    # Figura 2: tiempo medio vs N.
    fig, ax = plt.subplots(figsize=(6.5, 3.7))
    for algo in ALGOS:
        rows = [r for r in summary if r["algo"] == algo]
        rows.sort(key=lambda r: r["n"])
        ax.errorbar(
            [r["n"] for r in rows],
            [r["time_mean"] for r in rows],
            yerr=[r["time_std"] for r in rows],
            marker="o",
            capsize=3,
            linewidth=1.8,
            color=COLORS[algo],
            label=LABELS[algo],
        )
    ax.set_yscale("log")
    ax.set_xticks([10, 15, 20, 25])
    ax.set_xlabel("Número de destinos N")
    ax.set_ylabel("Tiempo medio (s, escala log)")
    ax.set_title("Tiempo de ejecución frente al tamaño", fontsize=10)
    ax.grid(True, which="both", alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "fig_time.png", dpi=220)
    plt.close(fig)

    # Figura 3: hipervolumen y diversidad.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, metric, title in zip(axes, ["hv_mean", "div_mean"], ["Hipervolumen normalizado", "Diversidad"]):
        for algo in ALGOS:
            rows = [r for r in summary if r["algo"] == algo]
            rows.sort(key=lambda r: r["n"])
            ax.plot([r["n"] for r in rows], [r[metric] for r in rows], marker="o", linewidth=1.6, color=COLORS[algo], label=LABELS[algo])
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("N")
        ax.grid(alpha=0.2)
    for ax in axes:
        ax.set_xticks([10, 15, 20, 25])
    axes[0].set_ylim(0, 1.05)
    axes[1].set_ylim(0, max(0.45, max(r["div_mean"] for r in summary) * 1.1))
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "fig_quality.png", dpi=220)
    plt.close(fig)

    # Figura 4: frentes de Pareto para N=20.
    inst = load_instance(ROOT / "instances" / "urban_n20.json")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for algo in ALGOS:
        sols = [s for run in grouped[inst.name] if run["algorithm"] == algo for s in run["archive"]]
        front = pareto_filter(sols)
        if not front:
            continue
        front.sort(key=lambda s: s["distance"])
        ax.plot(
            [s["distance"] for s in front],
            [s["risk"] for s in front],
            marker="o",
            markersize=4,
            linewidth=1.5,
            color=COLORS[algo],
            label=LABELS[algo],
        )
    ax.set_xlabel("Distancia total (km)")
    ax.set_ylabel("Riesgo acumulado")
    ax.set_title("Frontera de Pareto aproximada, N=20", fontsize=10)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "fig_pareto.png", dpi=220)
    plt.close(fig)

    print(f"Guardados {len(summary)} resúmenes y 4 figuras en results/")


if __name__ == "__main__":
    main()
