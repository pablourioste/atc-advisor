# ATC Advisor

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-neural%20networks-EE4C2C?logo=pytorch&logoColor=white)
![Tests](https://img.shields.io/badge/tests-6%2F6-brightgreen)
![Status](https://img.shields.io/badge/status-early%20development-orange)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![UPC](https://img.shields.io/badge/UPC-ESEIAAT-orange)

**A learning project for air traffic control (ATC) decision support.** The goal is a platform that shows several aircraft on a map, predicts their positions for the next minutes with a neural network, detects conflicts (pairs of aircraft that will get too close) and suggests efficient changes of altitude, speed, heading or sequence to the controller. The human controller always decides; the software only advises.

> [!IMPORTANT]
> **Not for operational use.** This is a student project for learning neural networks and optimization. It must never be used to control real traffic.

> [!NOTE]
> **Current status.** The project is at the start (phases 0 to 2). What exists today: the documentation and phase guides, an exact conflict detector for constant-velocity aircraft (`src/atc_advisor/conflict.py`) with 6 passing tests, and two learning examples (a small traffic simulator and a first trajectory neural network). The trajectory predictor, the optimizer and the UI are planned, not implemented. No results or validation are claimed yet.

## How it works

```
aircraft states -> trajectory prediction -> conflict detection -> optimizer -> suggestions -> UI -> human decides
 (simulated or      (neural network vs       (geometry, exact)   (constrained   (with a reason
  OpenSky data)      physics baseline)                            optimization)   for each one)
```

- The neural network does only the job it is good at: learning motion patterns from data. Every model is compared with a constant-velocity baseline.
- Separation rules (5 NM horizontal, 1000 ft vertical) are checked with explicit geometry in `conflict.py`, so safety never depends on a network's output alone.
- Inside the code everything is in SI units; NM, ft and kt are used only at input and display (`atc_advisor.units`).
- OpenSky data is a planned data source (phase 3); the current examples use simulated traffic.

More: [architecture and scope](docs/02-architecture-and-scope.md).

## Roadmap

| Phase | Goal | Result |
|---|---|---|
| [0. Documentation](phases/phase-0-documentation.md) | Understand the domain and fix the scope | You can explain the problem and the core scope |
| [1. Python basics](phases/phase-1-python-basics.md) | NumPy, pandas, Matplotlib, project habits | A small traffic simulator and plots |
| [2. Neural network basics](phases/phase-2-neural-network-basics.md) | Train a first small network | A runnable example that you can modify and explain |
| [3. Trajectory prediction](phases/phase-3-trajectory-prediction.md) | Predict real or simulated aircraft | A model compared with a physics baseline |
| [4. Optimizer](phases/phase-4-optimizer.md) | Resolve conflicts at the lowest cost | Ranked, verified suggestions |
| [5. UI](phases/phase-5-ui.md) | Put it on a screen | An interactive demo |

Phases 0 to 5 with simulated traffic are the core. Everything else is optional.

## Installation

Needs Python 3.12 or newer.

**Linux / macOS**

```bash
git clone https://github.com/pablourioste/atc-advisor.git
cd atc-advisor
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/pablourioste/atc-advisor.git
cd atc-advisor
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

If the project folder is synced by OneDrive, create the virtual environment outside it (for example in `$env:USERPROFILE\.venvs\atc`): syncing thousands of library files is slow and can lock files.

Optional extras: `pip install -e ".[optimization]"` (CasADi, SciPy) for phase 4 and `pip install -e ".[ui]"` (Streamlit, Plotly) for phase 5.

## Usage

```bash
pytest                                  # 6 tests of the conflict detector
python examples/phase1_python_basics.py # phase 1: small traffic simulator
python examples/phase2_trajectory_nn.py # phase 2: first trajectory network (needs PyTorch)
```

Conflict detection from Python:

```python
from atc_advisor.conflict import time_to_conflict
from atc_advisor.units import FT, NM

level = 35000 * FT
# Two aircraft head on, 100 NM apart, each at 250 m/s: seconds until separation is lost
t = time_to_conflict([0, 0, level], [250, 0, 0], [100 * NM, 0, level], [-250, 0, 0])
```

Positions are `[east, north, altitude]` in metres and velocities are in m/s. It returns `None` when there is no conflict within the look-ahead time.

## Validation

- `tests/test_conflict.py` checks the conflict detector against hand-computed cases (head-on, vertical separation, diverging, climbing through a level, look-ahead limit, crossing tracks).
- The neural network examples are learning exercises. **No prediction accuracy, optimizer result or comparison with real traffic is reported yet.**

## Documentation

| Document | Contents |
|---|---|
| [docs/README.md](docs/README.md) | Index of the documentation |
| [docs/01-domain-primer.md](docs/01-domain-primer.md) | ATC domain primer |
| [docs/02-architecture-and-scope.md](docs/02-architecture-and-scope.md) | Architecture and scope |
| [docs/03-considerations.md](docs/03-considerations.md) | Considerations and risks |
| [docs/04-references.md](docs/04-references.md) | Simulators, data and papers |
| [docs/05-claude-code-guide.md](docs/05-claude-code-guide.md) | Working with Claude Code in this repo |

## Structure

```
atc-advisor/
├── docs/              domain primer, architecture, considerations, references
├── phases/            one guide per phase, with tasks and a "done when" list
├── examples/          small scripts to learn from
├── src/atc_advisor/   the package: conflict, units; data/, prediction/, optimization/, ui/ (planned)
├── tests/             automated checks (pytest)
├── learning-log/      one short entry per working day
├── data/              local datasets, not committed (see data/README.md)
├── .claude/           Claude Code agents and skills for this project
├── CLAUDE.md          instructions for Claude Code
└── pyproject.toml     package and dependencies
```

## Contributing

It is a personal learning project, but suggestions are welcome through issues. Follow the rules in [CLAUDE.md](CLAUDE.md): SI units in code, separation always checked by `conflict.py`, report real results including bad ones, and never commit `data/`, model weights or credentials.

## License

[MIT](LICENSE) © 2026 Pablo Urioste.

## Citation

```bibtex
@software{urioste2026atcadvisor,
  author  = {Urioste, Pablo},
  title   = {ATC Advisor: learning project on air traffic control decision support},
  year    = {2026},
  url     = {https://github.com/pablourioste/atc-advisor},
  license = {MIT}
}
```

See also [CITATION.cff](CITATION.cff).
