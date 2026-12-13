# Planificación multiobjetivo de rutas de drones

Implementación y experimentación de tres enfoques para un circuito Hamiltoniano multiobjetivo sobre un grafo urbano dirigido y ponderado:

- `exact_bb/`: enumeración exacta para N=10 y ramificación y poda con cotas para N>10.
- `geo_heuristic/`: construcción por visibilidad, vecino cercano aleatorizado y 2-opt.
- `metaheuristic/`: simulated annealing con movimientos swap, inversión y recolocación, pulido 2-opt y archivo de Pareto.

## Estructura

```text
act2_daa/
├── common/              # geometría, modelo, dominancia, hipervolumen
├── exact_bb/            # exact_enum.py (Numba) y solver.py (B&B)
├── geo_heuristic/       # solver.py
├── metaheuristic/       # solver.py
├── instances/           # cuatro instancias JSON reproducibles
├── experiments/         # ejecución, memoria y análisis
├── results/             # raw.json, summary.csv, figuras
├── tests/               # pruebas de geometría, modelo y Pareto
├── run.py               # punto de entrada único
├── Makefile
└── requirements.txt
```

## Requisitos

Python 3.10+ y:

```bash
python3 -m pip install -r requirements.txt
```

`numba` se usa para enumerar exactamente las 10! permutaciones de N=10. Si no está disponible, `exact_bb` recurre a la búsqueda con poda y marca `complete=False`.

## Ejecución

```bash
python3 run.py --instance instances/urban_n15.json --algo all
python3 run.py --instance instances/urban_n20.json --algo meta --seed 7
make run INSTANCE=instances/urban_n10.json ALGO=exact
```

Cada solver devuelve un archivo de Pareto con `distance`, `risk`, `recharges`, `order` y `complete`. El campo `complete` solo es `True` para la enumeración exacta de N=10.

## Reproducir experimentos

```bash
make experiments
```

Genera:

- `results/raw.json`: 5 réplicas por algoritmo e instancia.
- `results/memory.json`: memoria pico Python medida con `tracemalloc`.
- `results/summary.csv` y `summary.json`: medias, desviaciones, hipervolumen normalizado, diversidad y recargas.
- `results/figures/`: mapa, tiempo, calidad y frentes de Pareto.

## Instancias

Cada JSON contiene:

```json
{
  "name": "urban_n15",
  "capacity": 260.0,
  "nodes": [{"id": 0, "x": 50, "y": 50, "charge": true}],
  "no_fly": [{"id": "NF1", "vertices": [[x, y], "..."]}],
  "risk_zones": [{"id": "RZ1", "weight": 0.8, "vertices": ["..."]}]
}
```

Las instancias se regeneran con:

```bash
python3 scripts/generate_instances.py
```

## Modelo y métricas

- Arista `(i,j)` con vector `(distancia, riesgo, consumo)`.
- Aristas que intersectan un polígono no-fly se consideran inviables.
- Riesgo = tasa base por km + longitud del segmento dentro de zonas de riesgo ponderada.
- Recarga: capacidad 260; se carga en un nodo marcado cuando la energía restante no alcanza el siguiente tramo hasta otra estación o el hub.
- Dominancia de Pareto sobre `(distancia, riesgo, recargas)`.
- Hipervolumen 2D normalizado por el área de referencia de cada instancia.
- Diversidad = distancia media al vecino más próximo en el espacio de objetivos normalizado.

## Pruebas

```bash
make test
```
