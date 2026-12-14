#!/usr/bin/env python3
"""Calcula métricas, tablas y figuras a partir de results/raw.json."""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.model import load_instance
from common.pareto import diversity_2d, hypervolume_2d, pareto_filter, reference_from_front
from common.search import compromise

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
FUENTES = (Path("C:/Windows/Fonts"), Path("/mnt/c/Windows/Fonts"))


def usar_calibri() -> None:
    for carpeta in FUENTES:
        if (carpeta / "calibri.ttf").exists():
            for f in ("calibri.ttf", "calibrib.ttf"):
                font_manager.fontManager.addfont(str(carpeta / f))
            plt.rcParams["font.family"] = "Calibri"
            plt.rcParams["font.size"] = 9
            return


def main() -> None:
    usar_calibri()
    raw = json.loads((ROOT / "results" / "raw.json").read_text(encoding="utf-8"))
    memoria = {}
    memoria_path = ROOT / "results" / "memory.json"
    if memoria_path.exists():
        for row in json.loads(memoria_path.read_text(encoding="utf-8")):
            memoria[(row["instance"], row["algo"])] = row["peak_py_mb"]

    grouped: dict[str, list[dict]] = {}
    for run in raw:
        grouped.setdefault(run["instance"], []).append(run)

    summary: list[dict] = []
    instance_metrics: dict[str, dict] = {}
    best_routes: dict[tuple[str, str], dict] = {}

    for instance_name, runs in sorted(grouped.items()):
        todas = [sol for run in runs for sol in run["archive"]]
        if not todas:
            continue
        # Referencia del hipervolumen: nadir de la frontera conjunta 2D.
        puntos = [(s["distance"], s["risk"]) for s in pareto_filter(todas)]
        reference = reference_from_front(puntos)
        ideal = (
            min(s["distance"] for s in todas),
            min(s["risk"] for s in todas),
        )
        nadir = (
            max(s["distance"] for s in todas),
            max(s["risk"] for s in todas),
        )
        area = max(1e-9, (reference[0] - ideal[0]) * (reference[1] - ideal[1]))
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
                run["hypervolume"] = (
                    hypervolume_2d([(s["distance"], s["risk"]) for s in sols], reference) / area
                    if sols
                    else 0.0
                )
                run["diversity"] = (
                    diversity_2d([(s["distance"], s["risk"]) for s in sols], ideal, nadir)
                    if len(sols) > 1
                    else 0.0
                )
                run["n_archive"] = len(sols)
                mejor = min(sols, key=compromise) if sols else None
                run["recharges_best"] = mejor["recharges"] if mejor else 0

            tiempos = [r["elapsed"] for r in algo_runs]
            hvs = [r["hypervolume"] for r in algo_runs]
            divs = [r["diversity"] for r in algo_runs]
            arch = [r["n_archive"] for r in algo_runs]
            recargas = [r["recharges_best"] for r in algo_runs]
            summary.append(
                {
                    "instance": instance_name,
                    "n": algo_runs[0]["n"],
                    "algo": algo,
                    "time_mean": statistics.mean(tiempos),
                    "time_std": statistics.pstdev(tiempos) if len(tiempos) > 1 else 0.0,
                    "mem_mean": memoria.get((instance_name, algo), 0.0),
                    "hv_mean": statistics.mean(hvs),
                    "hv_std": statistics.pstdev(hvs) if len(hvs) > 1 else 0.0,
                    "div_mean": statistics.mean(divs),
                    "div_std": statistics.pstdev(divs) if len(divs) > 1 else 0.0,
                    "recharges_median": statistics.median(recargas),
                    "recharges_min": min(recargas),
                    "recharges_max": max(recargas),
                    "arch_mean": statistics.mean(arch),
                    "complete_rate": statistics.mean(1.0 if r["complete"] else 0.0 for r in algo_runs),
                }
            )
            mejor = min(
                (s for r in algo_runs for s in r["archive"]),
                key=compromise,
                default=None,
            )
            if mejor is not None:
                best_routes[(instance_name, algo)] = mejor

    with (ROOT / "results" / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    (ROOT / "results" / "summary.json").write_text(
        json.dumps(
            {
                "summary": summary,
                "instance_metrics": instance_metrics,
                "best_routes": {f"{k[0]}|{k[1]}": v for k, v in best_routes.items()},
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    # Figura 1: mapa de N=15 con las rutas (incluidos los desvíos).
    inst = load_instance(ROOT / "instances" / "urban_n15.json")
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for zone in inst.no_fly:
        xs = [p[0] for p in zone.vertices] + [zone.vertices[0][0]]
        ys = [p[1] for p in zone.vertices] + [zone.vertices[0][1]]
        ax.fill(xs, ys, color="#c0392b", alpha=0.22, edgecolor="#922b21", linewidth=0.8, zorder=1)
    for zone in inst.risk_zones:
        xs = [p[0] for p in zone.vertices] + [zone.vertices[0][0]]
        ys = [p[1] for p in zone.vertices] + [zone.vertices[0][1]]
        ax.fill(xs, ys, color="#e67e22", alpha=0.13, edgecolor="#ca6f1e", linewidth=0.6, zorder=1)
    for node in inst.nodes[1:]:
        ax.scatter(
            node.x, node.y, s=24 if not node.charge else 44,
            marker="o" if not node.charge else "s",
            color="#34495e" if not node.charge else "#8e44ad", zorder=3,
        )
    ax.scatter(inst.nodes[0].x, inst.nodes[0].y, s=110, marker="*", color="black", zorder=4, label="Hub")
    handles = []
    for algo in ALGOS:
        sol = best_routes.get((inst.name, algo))
        if not sol:
            continue
        route = [0, *sol["order"], 0]
        xs, ys = [], []
        for a, b in zip(route, route[1:]):
            tramo = inst.leg_path(a, b)
            xs.extend(p[0] for p in tramo)
            ys.extend(p[1] for p in tramo)
        ax.plot(xs, ys, color=COLORS[algo], linewidth=1.6, alpha=0.9, label=LABELS[algo], zorder=2)
        handles.append(Line2D([0], [0], color=COLORS[algo], linewidth=1.6, label=LABELS[algo]))
    ax.set_title("Instancia N=15: mejores rutas", fontsize=10)
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.18)
    zonas = [
        Patch(facecolor="#c0392b", alpha=0.22, edgecolor="#922b21", label="Zona no-fly"),
        Patch(facecolor="#e67e22", alpha=0.13, edgecolor="#ca6f1e", label="Zona de riesgo"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#8e44ad", markersize=6, label="Recarga"),
    ]
    ax.legend(handles=zonas + handles, fontsize=6.5, loc="upper left", frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "fig_map.png", dpi=220)
    plt.close(fig)

    # Figura 2: tiempo medio frente a N.
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for algo in ALGOS:
        filas = sorted([r for r in summary if r["algo"] == algo], key=lambda r: r["n"])
        ax.errorbar(
            [r["n"] for r in filas],
            [r["time_mean"] for r in filas],
            yerr=[r["time_std"] for r in filas],
            marker="o", capsize=3, linewidth=1.6, color=COLORS[algo], label=LABELS[algo],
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
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for ax, metrica, titulo in zip(axes, ["hv_mean", "div_mean"], ["Hipervolumen", "Diversidad"]):
        for algo in ALGOS:
            filas = sorted([r for r in summary if r["algo"] == algo], key=lambda r: r["n"])
            ax.plot([r["n"] for r in filas], [r[metrica] for r in filas],
                    marker="o", linewidth=1.5, color=COLORS[algo], label=LABELS[algo])
        ax.set_title(titulo, fontsize=9)
        ax.set_xlabel("N")
        ax.set_xticks([10, 15, 20, 25])
        ax.grid(alpha=0.2)
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "fig_quality.png", dpi=220)
    plt.close(fig)

    # Figura 4: frentes de N=20, con el número de recargas como marca.
    inst = load_instance(ROOT / "instances" / "urban_n20.json")
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    marcadores = {0: "o", 1: "s", 2: "^", 3: "D", 4: "v"}
    for algo in ALGOS:
        sols = [s for run in grouped[inst.name] if run["algorithm"] == algo for s in run["archive"]]
        frente = sorted(pareto_filter(sols), key=lambda s: s["distance"])
        if not frente:
            continue
        for q in sorted({s["recharges"] for s in frente}):
            grupo = [s for s in frente if s["recharges"] == q]
            ax.scatter([s["distance"] for s in grupo], [s["risk"] for s in grupo],
                       marker=marcadores.get(q, "o"), s=34, color=COLORS[algo],
                       label=f"{LABELS[algo]} · {q} recarga{'s' if q != 1 else ''}")
        ax.plot([s["distance"] for s in frente], [s["risk"] for s in frente],
                color=COLORS[algo], linewidth=1.0, alpha=0.6)
    ax.set_xlabel("Distancia total (km)")
    ax.set_ylabel("Riesgo acumulado")
    ax.set_title("Frontera de Pareto aproximada, N=20", fontsize=10)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=6.5, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "fig_pareto.png", dpi=220)
    plt.close(fig)

    print(f"Guardados {len(summary)} resúmenes y 4 figuras en results/")


if __name__ == "__main__":
    main()
