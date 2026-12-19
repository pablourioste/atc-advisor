# ATC Advisor

A learning project: an air traffic control (ATC) decision-support platform that

1. shows several aircraft on a map,
2. predicts where each one will be in the next minutes with a neural network,
3. detects conflicts (pairs of aircraft that will get too close), and
4. suggests efficient changes of altitude, speed, heading or sequence to the controller.

The human controller always decides. The software only advises.

> **Not for operational use.** This is a student project for learning neural networks and optimization. It must never be used to control real traffic.

## How the pieces fit

```
aircraft states -> trajectory prediction -> conflict detection -> optimizer -> suggestions -> UI -> human decides
 (simulated or      (neural network vs       (geometry, exact)   (constrained   (with a reason
  OpenSky data)      physics baseline)                            optimization)   for each one)
```

The neural network does only the job it is good at, which is learning motion patterns from data. Separation rules are checked with explicit geometry, so safety never depends on a network's output alone. See [architecture and scope](docs/02-architecture-and-scope.md).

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

## Getting started

The virtual environment lives outside OneDrive, because syncing thousands of library files is slow and can cause locked files.

```powershell
python -m venv "$env:USERPROFILE\.venvs\atc"
```

```powershell
& "$env:USERPROFILE\.venvs\atc\Scripts\Activate.ps1"
```

```powershell
pip install -e ".[dev]"
```

Then, from this folder:

```powershell
pytest
```

```powershell
python examples/phase1_python_basics.py
```

```powershell
python examples/phase2_trajectory_nn.py
```

## Folder map

| Path | Contents |
|---|---|
| [docs/](docs/) | Domain primer, architecture, considerations, references, Claude Code guide |
| [phases/](phases/) | One guide per phase, with tasks and a "done when" list |
| [examples/](examples/) | Small scripts to learn from |
| [src/atc_advisor/](src/atc_advisor/) | The platform itself, mostly empty at the start |
| [tests/](tests/) | Automated checks |
| [learning-log/](learning-log/) | One short entry per working day |
| `data/` | Local datasets, not committed |

## Where to start

Read the [domain primer](docs/01-domain-primer.md), then open [phase 0](phases/phase-0-documentation.md).
