# ATC Advisor

**A learning project on decision support for air traffic control: predict trajectories, detect conflicts, suggest a way out.**

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-neural%20networks-EE4C2C?logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/status-early%20development-lightgrey)
[![License: PolyForm Noncommercial](https://img.shields.io/badge/license-PolyForm%20Noncommercial-yellow)](LICENSE)
![UPC](https://img.shields.io/badge/UPC-ESEIAAT-orange)

<p align="center">
  <img src="docs/img/traffic_demo.gif" width="100%" alt="Radar view of five simulated aircraft; two of them lose separation at 290 seconds and turn red">
</p>
<p align="center"><sub>Simulated traffic. At t = 0 the detector predicts that IBE123 and VLG456 will lose separation at 287 s; in the simulation, sampled every 5 s, it happens at 290 s.</sub></p>

> [!IMPORTANT]
> **Not for operational use.** A student project for learning neural networks and optimization. The controller always decides; the software only advises.

## What works today

- **Exact conflict detector.** Closed-form geometry for constant-velocity aircraft, with the 5 NM and 1000 ft minima ([`conflict.py`](src/atc_advisor/conflict.py)).
- **Traffic simulator.** Straight legs, climbs and constant-rate turns ([`simulator.py`](src/atc_advisor/data/simulator.py)).
- **First trajectory network.** A small PyTorch model compared with a constant-velocity baseline.
- **16 tests** for the detector and the simulator.

The trajectory predictor on real data, the optimizer and the interface are planned, not built.

## First result: when does a network help?

<p align="center">
  <img src="docs/img/phase2_result.png" width="90%" alt="Learning curve, and the sharpest test turn predicted by the network and by constant velocity">
</p>

| Mean position error, 60 s ahead | Constant velocity | Network |
|---|---:|---:|
| Straight flights | 161 m | **103 m** |
| Turning flights | 6131 m | **167 m** |

Simulated flights never seen in training. A straight-line extrapolation cannot follow a turn; the network can. This is a learning exercise and says nothing yet about real traffic.

## How it works

```mermaid
flowchart LR
    A[Aircraft states] --> B[Trajectory<br/>prediction]
    B --> C[Conflict detection<br/>exact geometry]
    C --> D[Optimizer]
    D --> E[Suggestions<br/>with a reason]
    E --> F[Controller decides]
    classDef done fill:#d5f2ea,stroke:#00a888,color:#191919
    classDef plan fill:#f4f4f4,stroke:#aaaaaa,color:#191919,stroke-dasharray:4
    class A,C done
    class B,D,E,F plan
```

Green blocks exist; dashed ones are in progress or planned. Separation is always checked by explicit geometry, so safety never rests on a network's output.

## Quick start

```bash
git clone https://github.com/pablourioste/atc-advisor.git
cd atc-advisor
python3 -m venv .venv && source .venv/bin/activate    # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

pytest                                    # 16 tests
python examples/phase1_traffic_demo.py    # the animation above
python examples/phase2_trajectory_nn.py   # the network (needs PyTorch)
```

```python
from atc_advisor.conflict import time_to_conflict
from atc_advisor.units import FT, NM

level = 35000 * FT
# Head on, 100 NM apart, 250 m/s each: seconds until separation is lost
t = time_to_conflict([0, 0, level], [250, 0, 0], [100 * NM, 0, level], [-250, 0, 0])
```

SI units inside the code: positions are `[east, north, altitude]` in metres, velocities in m/s.

## Roadmap

| Phase | Goal | Status |
|---|---|---|
| [0. Documentation](phases/phase-0-documentation.md) | Understand the domain, fix the scope | Done |
| [1. Python basics](phases/phase-1-python-basics.md) | Traffic simulator and plots | In progress |
| [2. Neural networks](phases/phase-2-neural-network-basics.md) | A first small network | First example |
| [3. Trajectory prediction](phases/phase-3-trajectory-prediction.md) | Real or simulated traffic against a physics baseline | Planned |
| [4. Optimizer](phases/phase-4-optimizer.md) | Resolve conflicts at the lowest cost | Planned |
| [5. Interface](phases/phase-5-ui.md) | Interactive demo | Planned |

## Documentation

[Domain primer](docs/01-domain-primer.md) · [Architecture and scope](docs/02-architecture-and-scope.md) · [Considerations and risks](docs/03-considerations.md) · [References](docs/04-references.md) · [Learning log](learning-log/)

## Citation and license

Cite with [CITATION.cff](CITATION.cff). Free for noncommercial use, including study and research, under the [PolyForm Noncommercial License 1.0.0](LICENSE). Commercial use needs written permission.

---

<sub>**Pablo Urioste** · Aerospace engineering, UPC-ESEIAAT · [GitHub](https://github.com/pablourioste) · [LinkedIn](https://www.linkedin.com/in/pablo-urioste-alarc%C3%B3n-239804235)<br>More projects: [uavtraj-opt](https://github.com/pablourioste/uavtraj-opt) · [NavierStokesSolver](https://github.com/pablourioste/NavierStokesSolver) · [SpaceAnalogs](https://github.com/pablourioste/SpaceAnalogs) · [OptiBalloonC](https://github.com/pablourioste/OptiBalloonC) · [Cubli](https://github.com/NiccoloTonetto/Cubli-Space-challenge-2026)</sub>
