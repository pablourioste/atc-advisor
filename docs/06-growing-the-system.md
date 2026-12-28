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
| Earlier aircraft on the route | `prediction/routes.py` | Same tracks as the recordings |
| Routes of other days | `prediction/route_book.py` | A home-made flight plan. Never uses the day that is predicted |
| The whole predictor | `prediction/predictor.py` | Network, then three corrections with the routes, then margins |
| The same in one network | `prediction/chooser.py` | Sees every path and chooses among them. Same way of using it as `predictor.py` |
| Wrong clocks in the data | `prediction/feed.py` | Marks the moments and widens the margins. Checked with `examples/feed_report.py` |
| Exam of the predictor | `examples/final_exam.py` | New days only, limits written before. See below |

## The exam of the prediction

A network is joined to the resolver only after `examples/final_exam.py` says READY on two days that nobody has used for anything. Each day is an exam once: a day that has shown a mistake, or has helped to choose something, is then used only for training.

Recorded traffic cannot say if a red alert was right. In most of the "false" ones the pilot selected another altitude after the alert, so somebody may have solved that conflict. The exam therefore uses **shifted traffic** (`examples/shifted_traffic.py`): every aircraft keeps its real path, moved in time by a random multiple of 5 minutes. The pairs that meet were never separated by a controller, and what happens next is known.

What the exam does not measure: the shifted aircraft do not avoid each other, real losses of 5 NM are too few to give a percentage, and all the days are from December 2026.

## What can be added, and where it plugs in

| Future piece | Plugs into | What is really missing |
|---|---|---|
| Another aircraft type | `aircraft_type("B738")` | Check it against real flights |
| Flight plans and waypoints | Input of the prediction; route of the resolver | A source of real plans: today they are guessed from other days. The largest error is still a turn that has not started |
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
