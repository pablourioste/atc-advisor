# Growing the system

What exists today is the first piece: **one en-route sector**. This page says how the pieces connect, so that the rest can be added without rewriting them.

## The pieces today

```mermaid
flowchart LR
    D[Traffic<br/>simulated or recorded] --> P[Prediction<br/>physics + network + margin]
    D --> E[Engine<br/>aircraft that obey]
    R[Separation rules] --> A
    R --> O
    P --> A[Alerts<br/>red / yellow]
    E --> O[Resolver<br/>ranked manoeuvres]
    O --> C[Controller loop<br/>looks again, corrects]
    C --> O
    A -.next.-> O
    A --> U[Screen]
    C --> U
```

Solid lines work. The dotted line is the next step.

| Piece | File | Contract |
|---|---|---|
| Aircraft | `engine.py`, `point_mass.py` | `interfaces.FlightModel` |
| Separation rules | `rules.py` | `Minima` |
| Geometry (the only judge) | `conflict.py` | Never replaced by a network |
| Conflicts on real paths | `separation.py` | Any `FlightModel`, any `Minima` |
| Prediction | `prediction/` | Positions, shape (aircraft, horizons, 3) |
| Margin | `prediction/uncertainty.py` | `interfaces.MarginModel` |
| Alerts | `alerts.py` | Any prediction, margin and `Minima` |
| Manoeuvres | `optimization/resolver.py` | Any `FlightModel`; its options are in `Settings` |
| Wake turbulence in cruise | `wake.py` | A cost and a warning for the resolver, never a separation rule |
| Closed loop | `controller.py` | `update(time, flights)` returns the new orders. With a person: `look`, then `accept` |
| Fleet | `fleet.py`, `performance.py` | 36 types. Checked with `examples/fleet_validation.py` |
| Screen | `ui/`, `examples/screen.py` | `Simulation` and `Recorded` have no graphics, so another screen can use them |
| Earlier aircraft on the route | `prediction/routes.py` | Same tracks as the recordings. **On trial**: see `examples/routes_report.py` |

## What can be added, and where it plugs in

| Future piece | Plugs into | What is really missing |
|---|---|---|
| Another aircraft type | `aircraft_type("B738")` | Check it against real flights |
| Flight plans and waypoints | Input of the prediction; route of the resolver | A source of plans. The largest error today is a turn that has not started |
| Approach and landing | `FlightModel`, `Minima` | Flaps and gear, engine model below FL100, runway, wake turbulence **that depends on the pair**, sequencing |
| Take-off and climb | `FlightModel` | The same low-altitude model |
| Several sectors | A layer above the airspace | Hand-over between controllers |
| Weather | `wind(x, y, altitude)` | Forecast data, areas to avoid as a new constraint |
| Live traffic | The same tracks as the recordings | A permitted data source |

Two known limits of the present contracts:

- `Minima` is one pair of numbers for everybody. The wake separation of the approach needs a function of the two aircraft.
- `Clearance` holds heading, speed and level. Routes, holdings and approaches need new kinds of clearance.

They are not built now, because without a real case the design would be a guess.

## Rules for every new piece

1. It has its own tests, against a formula, a table or real data that do not come from itself.
2. `conflict.py` has the last word on separation.
3. A network must beat tuned physics on aircraft it has never seen, or it is not used.
4. Values from regulations carry their source, or the note "to verify".
