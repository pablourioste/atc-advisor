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
    A --> J[Join<br/>who is in the problem]
    J --> O
    A --> U[Screen]
    C --> U
```

The screen does not show the proposals of the join yet.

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
| The wind ahead | `prediction/wind.py`, `prediction/wind_push.py` | Measured by other aircraft. A small network learns how much of its push is missing |
| From the alert to the proposal | `joined.py` | `problem_of` then `propose`. Judged with `examples/join_report.py` |
| An aircraft on its predicted route | `predicted_flight.py` | A `FlightModel` that follows the network until it gets an order |
| The same flight, faster | `native.py`, `cpp/flight.cpp` | Same result as Python, or Python is used. `ATC_NATIVE=0` turns it off |
| Exam of the predictor | `examples/final_exam.py` | New days only, limits written before. See below |

## The exam of the prediction

A network is joined to the resolver only after `examples/final_exam.py` says READY on two days that nobody has used for anything. Each day is an exam once: a day that has shown a mistake, or has helped to choose something, is then used only for training.

Recorded traffic cannot say if a red alert was right. In most of the "false" ones the pilot selected another altitude after the alert, so somebody may have solved that conflict. The exam therefore uses **shifted traffic** (`examples/shifted_traffic.py`): every aircraft keeps its real path, moved in time by a random multiple of 5 minutes. The pairs that meet were never separated by a controller, and what happens next is known.

What the exam does not measure: the shifted aircraft do not avoid each other, real losses of 5 NM are too few to give a percentage, and there are no days of winter storms or of spring.

The network in use was trained with 11 days of June, September and December 2026. It passed on 16 and 17 September, days that were not even downloaded when it was frozen. What we learned on the way:

- **Several seasons.** Trained only with December, the margins of 95 % were too short in other months. With three seasons they stay inside the limits on every day tested.
- **Days before, near the day.** The routes of other days are the home-made flight plan. With only 2 days before, the gain over tuned physics on 27 December falls from 33.3 % to 27.3 %. Import the week before of any day that is examined.
- **More days of the same season, or a larger network**, give nothing.
- **Turns without any sign yet** are still the largest error: about 4 NM of mean at 5 minutes. The missing information is the flight plan.

### Yellow alerts

The horizontal and the vertical margin share one budget (`alerts.py`): a yellow needs all of one, or half of each, but not all of both. Chosen on 26 and 27 December, then checked on an hour of 15 September that was not used to choose it: 3531 yellow alerts in recorded traffic became 2672 (-24 %), and in shifted traffic all the 393 losses within 2 minutes were still warned. Each alert says in `need` how much of the budget it takes. The screen puts the ones above one half in a closed list: they come true about 7 times less often.

## How the join is judged

The aircraft of a red alert get a plan made with what the network **expects**. Then, in shifted traffic, everybody flies what it **really** flew, and the ones with an order fly the change of that order. The question is if separation is lost. So a plan has to survive the errors of the network:

- It must hold with the whole 95 % margin of both aircraft. If no plan does, it tries 75, 50, 25 and 0 % of it, and the plan says which part it can take.
- It must also hold with a pilot who needs 60 s. If no plan does, it says that it needs quick pilots.
- The horizontal buffer of 1 NM is reduced only for two aircraft that are already inside it. The minimum never is.

This is an estimate, not a proof: the effect of an order comes from the aircraft model, and only the next 5 minutes can be judged.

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
