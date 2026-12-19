# ATC Advisor: instructions for Claude

Learning project: an ATC decision-support platform (trajectory prediction, conflict detection, optimizer, UI). Not for operational use.

## The user

Aerospace engineering student. Strong in optimization (IPOPT/CasADi, MPC, A*), C++ and Python. New to neural networks and to ATC. The main goal is **learning**, not only a finished product.

- Explain new ML and ATC concepts briefly, with links to optimization ideas when they help.
- For learning tasks, offer a hint or a small skeleton before a complete solution, unless a complete solution is requested.
- Keep documentation and code in English.

## Commands

- Environment: `& "$env:USERPROFILE\.venvs\atc\Scripts\Activate.ps1"`
- Install: `pip install -e ".[dev]"`
- Tests: `pytest`
- Examples: `python examples/phase2_trajectory_nn.py`

## Rules

- SI units inside the code. Convert to NM, ft and kt only at input and display, with `atc_advisor.units`.
- Heading is clockwise from north: `vx = V sin(heading)` (east), `vy = V cos(heading)` (north).
- Separation is always checked by `conflict.py`, never by a network.
- Every prediction model is compared with the constant-velocity baseline.
- Split train and test by flight, never by row.
- Fix random seeds, and report real results, including bad ones.
- Do not invent regulatory values. Cite the source or mark the value "to verify".
- Never commit `data/`, model weights or credentials.
- Stay in the current phase (`phases/`). Suggest optional features, but do not build them unasked.

## Map

- Scope and design: `docs/02-architecture-and-scope.md`
- Current phase: the newest entry in `learning-log/`
