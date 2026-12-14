# Planificación multiobjetivo de rutas de drones

Repositorio: https://github.com/jowel2701/DAA-Act2

Tres enfoques para un circuito Hamiltoniano multiobjetivo (distancia, riesgo y
recargas) sobre un grafo urbano dirigido y ponderado, con zonas no-fly que se
rodean por un grafo de visibilidad:

- `exact_bb/`: ramificación y poda multiobjetivo con poda por dominancia del
  archivo. Exacta para N = 10 y cualquier-tiempo para N mayores.
- `geo_heuristic/`: envolvente convexa, inserción más barata y 2-opt guiado por
  cruces de segmentos.
- `metaheuristic/`: simulated annealing con archivo de Pareto y pulido 2-opt.

## Estructura

```text
act2_daa/
├── common/              # geometría, visibilidad, modelo, Pareto y búsqueda local
├── exact_bb/            # B&B multiobjetivo (Numba)
├── geo_heuristic/       # heurística geométrica
├── metaheuristic/       # simulated annealing
├── instances/           # cuatro instancias JSON reproducibles
├── experiments/         # ejecución, memoria y análisis
├── results/             # raw.json, memory.json, summary.* y figuras
├── scripts/             # generador de instancias
├── tests/               # pruebas de geometría, modelo, Pareto, B&B y solvers
├── run.py               # punto de entrada único
├── Makefile
└── requirements.txt
```

## Requisitos

Python 3.10+ y:

```bash
python3 -m pip install -r requirements.txt
```

`numba` acelera el B&B. Si no está disponible, `exact_bb` usa una enumeración
con el propio modelo (más lenta, válida para N ≤ 10).

## Ejecución

```bash
python3 run.py --instance instances/urban_n15.json --algo all
python3 run.py --instance instances/urban_n20.json --algo meta --seed 7
make run INSTANCE=instances/urban_n10.json ALGO=exact
```

Cada solver devuelve un archivo de Pareto con `distance`, `risk`, `recharges`,
`order` y `complete`. `complete` solo es `True` en la enumeración exacta de
N = 10.

## Reproducir experimentos

```bash
make experiments
```

Genera `results/raw.json` (5 réplicas por algoritmo e instancia),
`results/memory.json` (pico con `tracemalloc`), `results/summary.csv` y
`summary.json` (medias, desviaciones, hipervolumen, diversidad y recargas) y las
cuatro figuras.

## Instancias

Cada JSON contiene nodos (con `charge` para las estaciones), polígonos `no_fly`,
zonas de riesgo con peso y la capacidad de la batería. Se regeneran con:

```bash
python3 scripts/generate_instances.py
```

La capacidad se calibra de forma determinista: parte de la energía de una ruta
de referencia y sube hasta que al menos el 25 % de las permutaciones aleatorias
son factibles, de modo que las recargas discriminen sin hacer el problema
irresoluble.

## Modelo y métricas

- Arista con vector `(distancia, riesgo, consumo)`. Si el segmento directo cruza
  una zona no-fly, se sustituye por el camino más corto que la rodea por sus
  vértices (grafo de visibilidad + Dijkstra).
- Riesgo = tasa base por km + longitud dentro de zonas de riesgo ponderada.
- Recargas: política voraz sobre la capacidad; se carga en una estación solo si
  la energía no alcanza para el siguiente tramo hasta otra estación o el hub.
- Dominancia de Pareto sobre `(distancia, riesgo, recargas)`.
- Hipervolumen 2D normalizado, con referencia en el nadir de la frontera
  conjunta más un 10 %.
- Diversidad = distancia media entre todos los pares de soluciones del archivo,
  en el espacio normalizado.

## Resultados principales

| n | B&B (s) | Geom. (s) | SA (s) | HV B&B | HV Geom. | HV SA |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1.30 | 0.17 | 2.00 | 0.734 | 0.692 | 0.733 |
| 15 | 4.01 | 0.98 | 2.02 | 0.665 | 0.684 | 0.668 |
| 20 | 4.01 | 1.05 | 2.09 | 0.710 | 0.609 | 0.617 |
| 25 | 4.01 | 1.08 | 2.13 | 0.813 | 0.511 | 0.350 |

Media de cinco réplicas. El B&B es exacto en N = 10 (explora 953.154 nodos de 10!) y
cualquier-tiempo en el resto; la heurística geométrica es la más rápida y
competitiva hasta N = 15.

## Pruebas

```bash
make test
```
