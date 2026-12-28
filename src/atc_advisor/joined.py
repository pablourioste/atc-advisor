"""From a red alert in real traffic to a proposal: the network, the alerts and the resolver together (SI units).

    alerts = find_alerts(windows, prediction, margins, minima)
    problem = problem_of(alerts[0], alerts, windows, prediction)
    advice = propose(problem)

1. The network says where everybody will be, and `alerts` which pairs will lose separation.
2. `problem_of` takes the aircraft of the alert, the ones in other red alerts with them, and everybody that comes near,
   to a flat map around the conflict. Only the first ones can get orders.
3. The resolver tries its manoeuvres with `PredictedFlight`: they leave the predicted route, not a straight line.

It proposes and explains. It never sends anything, and `conflict.py` has the last word on separation.
"""

from dataclasses import dataclass

import numpy as np

from .alerts import RED, _plane
from .engine import Airspace
from .optimization.resolver import Settings, advise
from .predicted_flight import from_prediction
from .prediction.windows import HORIZONS, to_latlon
from .rules import EN_ROUTE, Minima
from .units import FT, NM

# 100 ft of tolerance: the altitude of ADS-B comes in steps of 25 ft for each aircraft, as in ui/recorded.py.
MINIMA = Minima(EN_ROUTE.horizontal, 900 * FT)
# The network sees 5 minutes. A vector must be back on the route 8 min from now, and the plan safe for 10. After the
# fifth minute the routes go on straight, so that part of the check is only a precaution.
SETTINGS = Settings(minima=MINIMA, look_ahead=480.0, horizon=600.0)
NEAR = 50 * NM  # the others matter if they come nearer than this to one that can get orders (assumed)
SAME_AIR = 5000 * FT  # and are less than this above or below: a manoeuvre changes the level 2000 ft at most


@dataclass(frozen=True)
class Problem:
    airspace: Airspace
    movers: frozenset  # the aircraft in the red alerts
    guessed: tuple  # aircraft whose performance is not from their own type
    centre: tuple  # latitude and longitude of (0, 0) [rad]


def problem_of(alert, alerts, windows, prediction, types=None, winds=None, margins=None):
    """With the `margins` of the network (95 %), the resolver looks for a plan that survives its errors.

    `types` is {id: ICAO code} and `winds` {id: (east, north)}, for the ones that are known."""
    movers = {alert.a, alert.b}
    while True:  # everybody linked by red alerts is one problem
        more = {i for x in alerts if x.level == RED and {x.a, x.b} & movers for i in (x.a, x.b)}
        if more <= movers:
            break
        movers |= more
    lat, lon = to_latlon(prediction[:, :, :2], windows.now)
    lat, lon = np.column_stack([windows.now[:, 1], lat]), np.column_stack([windows.now[:, 2], lon])
    ours = np.isin(windows.group, list(movers))
    first = np.flatnonzero(windows.group == alert.a)[0]
    centre = lat[first, 0], lon[first, 0]
    x, y = _plane(lat, lon, *centre)
    height = np.column_stack([windows.altitude, windows.altitude[:, None] + prediction[:, :, 2]])

    away = np.hypot(x[:, None] - x[ours][None], y[:, None] - y[ours][None])
    level = np.abs(height[:, None] - height[ours][None]) < SAME_AIR
    near = ((away < NEAR) & level).any(axis=(1, 2)) | ours
    flights, guessed = [], []
    for n in np.flatnonzero(near):
        name = windows.group[n]
        goal = None if windows.intent is None else windows.altitude[n] + windows.intent[n]
        points = np.column_stack([x[n], y[n], height[n]])
        doubt = None if margins is None else np.vstack([[0.0, 0.0], margins[n]])
        flight, known = from_prediction(str(name), (types or {}).get(name, ""), (0, *HORIZONS), points, goal, (winds or {}).get(name), doubt)
        flights.append(flight)
        if not known:
            guessed.append(str(name))
    return Problem(Airspace(flights), frozenset(map(str, movers)), tuple(guessed), centre)


def propose(problem, settings=SETTINGS):
    """Return the `Advice` of the resolver. Its plans are safe only if everybody else does what the network expects."""
    return advise(problem.airspace, settings, movers=problem.movers)
