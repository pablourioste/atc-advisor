# Architecture and scope

## Core and optional scope

| Core (needed for a complete demo) | Optional (only after the core works) |
|---|---|
| One en-route sector, 2 to 10 aircraft | Arrival sequencing with wake turbulence |
| Simulated traffic | Real ADS-B data from OpenSky |
| Constant-velocity baseline and a small network | LSTM, Transformer, interaction between aircraft |
| Conflict detection by geometry | Probabilistic conflict detection |
| Altitude, speed and heading suggestions | Wind and weather, storms to avoid |
| 2D map with accept / reject | 3D view, WebATM, voice transcription |
| A written reason for each suggestion | Reinforcement learning with bluesky-gym |

Rule: an optional item starts only when every core item works from end to end.

## Modules

| Module | Input | Output | Phase |
|---|---|---|---|
| `data` | Simulator, later OpenSky | Clean tables of states | 1, 3 |
| `prediction` | Last N states of each aircraft | Future positions | 2, 3 |
| `conflict.py` | States or predicted tracks | Pairs in conflict and when | Done for constant velocity |
| `optimization` | Conflicts and limits | Ranked manoeuvres | 4 |
| `ui` | All of the above | Map and suggestion list | 5 |

A state is `(aircraft id, time, x, y, altitude, vx, vy, vertical rate)` in SI units and a local east/north plane.

## Design decisions

1. **The network predicts, and the optimizer decides.** A network trained to output manoeuvres directly would need expert labels or reinforcement learning, and would be hard to explain. Splitting the problem also uses existing optimization knowledge (IPOPT/CasADi, MPC, A*).
2. **Every model must beat a baseline.** Constant velocity is very good for straight flight. A network that does not beat it adds no value.
3. **Every suggestion is checked again.** After the optimizer, a separate check confirms that the new trajectories are separated from all aircraft, not only from the one in conflict.
4. **Simulation first.** Simulated data has known answers, no missing values and no access limits.

## Optimizer formulation (first version)

For each aircraft *i*, choose a heading change Δψ, a speed change ΔV and an altitude change Δh:

$$\min \sum_i w_\psi\,\Delta\psi_i^2 + w_V\,\Delta V_i^2 + w_h\,\Delta h_i^2 + w_n\,n_i$$

where *n_i* is 1 if aircraft *i* is asked to move, subject to

- separation for every pair at every time in the look-ahead window,
- speed limits, maximum turn and allowed flight levels.

Separation is an "either horizontal **or** vertical" condition, so the problem is not convex. Two good routes are:

- **Start here:** list a small set of realistic manoeuvres (±1000 ft, ±10° to ±30°, ±10 kt), discard the unsafe ones and rank the rest. It is simple, easy to explain and gives a reference answer.
- **Then:** a mixed-integer formulation, or a nonlinear program in CasADi with several starting points, because IPOPT finds only local solutions.

## How success is measured

| Part | Metric |
|---|---|
| Prediction | Mean position error at 30, 60, 120 s, compared with constant velocity |
| Detection | Missed conflicts and false alarms |
| Resolution | Share of conflicts resolved, new conflicts created (target: 0), extra distance |
| System | Time from new data to suggestion |
