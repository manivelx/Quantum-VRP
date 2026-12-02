<p align="center">
  <img src="./logo.svg" width="96" height="96" alt="RouteWeave connected route network" />
</p>
<h1 align="center">RouteWeave</h1>
<p align="center"><strong>Finding efficient routes across a constrained fleet.</strong></p>
<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&labelColor=20232a&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&labelColor=20232a&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Capacitated_VRP-3977C3?style=for-the-badge&labelColor=20232a" alt="Capacitated VRP" />
  <img src="https://img.shields.io/badge/QPSO-8B75D7?style=for-the-badge&labelColor=20232a" alt="QPSO" />
</p>


RouteWeave is a team Smart India Hackathon 2026 prototype for the Capacitated Vehicle Routing Problem. It compares QPSO, hybrid QPSO + GA, PSO and GA, with offline benchmarks and a Streamlit road-map application.
## Optimisation methods

| Method | Role |
|---|---|
| QPSO | Quantum-behaved particle swarm optimisation |
| Hybrid QPSO + GA | QPSO combined with a genetic algorithm |
| PSO | Classical particle swarm baseline |
| GA | Genetic algorithm baseline |

The repository also uses nearest-neighbour seeding, adaptive beta decay, stagnation restarts, a CVRP decoder and 2-opt local search.

“Quantum-inspired” describes the QPSO update rule. The software runs on conventional computers; it does not use quantum hardware or claim quantum speedup. These are established algorithms applied to CVRP, not newly invented optimisers.

## Reproduce the offline benchmark

No map download is needed for the offline benchmark.

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python -m benchmarks.offline
```

The default benchmark uses `data/sample_customers.csv` (30 customers around Pune), estimates road distance as haversine distance multiplied by 1.3, and evaluates each algorithm over five seeds. Generate another instance with:

```bash
python -m benchmarks.offline --generate 40 --seed 7
```

### Recorded sample

30 customers, 3 vehicles (capacity 200), 5 seeds and 100 iterations:

| Algorithm | Mean km | Best km | Mean seconds |
|---|---:|---:|---:|
| QPSO | 49.06 | 46.69 | 0.08 |
| Hybrid QPSO + GA | 45.91 | 44.90 | 0.33 |
| PSO | 71.22 | 61.57 | 0.05 |
| Genetic Algorithm | 66.31 | 57.96 | 0.15 |

QPSO and the hybrid include 2-opt in these results; PSO and GA do not. The benchmark is one small instance and five seeds, not evidence that one optimiser is universally superior.

## Map application

Install the app dependencies and launch Streamlit:

```bash
pip install -r requirements-app.txt
streamlit run app.py
```

The app loads OpenStreetMap road data and applies selectable hour, weather and congestion scenarios. It does not consume a live traffic feed or reroute vehicles during delivery.

## Engineering notes

The 2-opt implementation was changed from full-route rescoring to evaluating only the four affected edges. Tests compare the optimised calculation against the previous method. On the recorded 300-customer test, QPSO improved from 4.7 s to 0.7 s; the hybrid improved from more than 9 minutes to about 38 s.

The 1,000-customer stress input is kept separately at `data/customers_stress_1000.csv`; it is not the default example.

## Source map

- `algorithms/` — QPSO, hybrid QPSO + GA, PSO and GA.
- `vrp/` — CVRP model, objective, constraints and validation.
- `graph/`, `routing/`, `navigation/` — road graph and route handling.
- `traffic/` — scenario traffic and dynamic edge weights.
- `benchmarks/` — offline and road-graph benchmarks.
- `tests/` — algorithm and integration tests.

This is a team project. Individual contributor credits are intentionally omitted until the team confirms names and roles. MIT licensed; see [LICENSE](LICENSE).
