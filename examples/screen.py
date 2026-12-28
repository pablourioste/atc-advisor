"""A simple screen to see the system working. It opens in the browser, only on this computer.

Simulation:       invented traffic. The optimizer proposes, you accept or reject.
Recorded traffic: real aircraft over Iberia. The network gives red and yellow alerts, the resolver
                  proposes what to do with the red ones, and the recording says what really happened.

Run from the project folder:  python examples/screen.py [port]
Close it with Ctrl+C.
"""

import io
import json
import math
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from atc_advisor import scenarios
from atc_advisor.optimization.resolver import LESS_ROOM, Settings
from atc_advisor.ui.simulation import Simulation
from atc_advisor.units import FT, KT, NM

ROOT = Path(__file__).parents[1]
DURATION = 1200  # s of a simulation
RECORDING = ROOT / "data" / "adsblol" / "traffic_20261227_12.csv.gz"  # the network never trained with this day
WINDS = RECORDING.with_name("wind_20261227.csv.gz")
ROUTES = "routes_20261227.csv.gz"  # of the day of the recording: only to know the flight numbers
REGION = (35, 45, -11, 6)  # south, north, west, east [deg]
WARM_UP = 1200  # s of the recording that only feed the memory of routes


# --- Simulation ---


class Player:
    """Flies a `Simulation` in its own thread, at the speed that the person wants."""

    def __init__(self, airspace, title, seed):
        self.sim, self.title = Simulation(airspace, seed=seed), title
        self.lock = threading.RLock()
        self.playing, self.auto, self.speed = False, False, 10.0
        self.thinking, self.closed, self.error = False, False, ""
        self.offers = []  # [(plan, {id: path})]: what is on the screen, less the rejected ones
        self.version = 0  # of the paths and offers, which are too long to send every time
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        owed, last = 0.0, time.perf_counter()
        try:
            self._look()  # to have something to see before pressing play
            while not self.closed:
                time.sleep(0.04)
                now = time.perf_counter()
                owed, last = min(owed + (now - last) * self.speed, 10.0), now
                if not self.playing or self.sim.waiting or self.sim.time >= DURATION:
                    owed = 0.0
                while owed >= 1 and not self.closed and not self.sim.waiting:
                    if self.sim.must_look():
                        self._look()
                        owed, last = 0.0, time.perf_counter()
                        continue
                    with self.lock:
                        self.sim.step()
                    owed -= 1
        except Exception:  # the screen must say it: a frozen map that looks normal is dangerous
            traceback.print_exc()
            self.error = traceback.format_exc().strip().splitlines()[-1]

    def _look(self):
        # Without the lock: it takes seconds, and nothing moves meanwhile.
        self.thinking = True
        self.sim.look()
        advice = self.sim.advice
        plans = advice.plans or ([advice.least_bad] if advice.least_bad else [])
        offers = [(plan, self.sim.path_of(plan)) for plan in plans] if self.sim.waiting else []
        with self.lock:
            self.offers, self.thinking = offers, False
            self.version += 1
            if self.auto and self.sim.waiting:
                self._decide_alone()

    def _decide_alone(self):
        if self.offers:
            self.sim.accept(self.offers[0][0])
        else:
            self.sim.ignore()
        self.offers = []
        self.version += 1

    def command(self, order):
        with self.lock:
            name, value = order["do"], order.get("value")
            if name == "play":
                self.playing = bool(value)
            elif name == "speed":
                self.speed = min(max(float(value), 1.0), 100.0)
            elif name == "auto":
                self.auto = bool(value)
                if self.auto and self.sim.waiting and not self.thinking:
                    self._decide_alone()
            elif self.thinking or not self.sim.waiting or order.get("version") != self.version:
                return  # an old click: the problem on the screen is no longer this one
            elif name == "accept":
                self.sim.accept(self.offers[int(value)][0])
                self.offers, self.playing = [], True
            elif name == "reject":
                self.offers.pop(int(value))
                self.sim.log.append((self.sim.time, "rejected", None, None))
            elif name == "ignore":
                self.sim.ignore()
                self.offers, self.playing = [], True
            if name in ("accept", "reject", "ignore"):
                self.version += 1

    def state(self, known):
        with self.lock:
            sim = self.sim
            flights = [flight_state(i, f, sim.trails[i]) for i, f in sim.followers.items()]
            result = {
                "title": self.title, "time": sim.time, "duration": DURATION, "flights": flights,
                "playing": self.playing, "speed": self.speed, "auto": self.auto, "thinking": self.thinking,
                "waiting": sim.waiting and not self.thinking, "error": self.error, "version": self.version,
                "closest": None if math.isinf(sim.closest) else sim.closest / NM, "lost": sim.lost,
                "too_close": too_close(sim),
                "log": [{"time": t, "text": event(*e)} for t, *e in sim.log[-30:]],
            }  # fmt: skip
            if self.version != known:
                advice = sim.advice
                result["paths"] = {i: line(p) for i, p in sim.paths.items()}
                result["conflicts"] = [
                    {"a": c.a, "b": c.b, "at": sim.next_look - 30 + c.start, "distance": c.distance / NM}
                    for c in (advice.conflicts if advice and sim.waiting else [])
                ]
                result["wakes"] = [wake(e, sim.next_look - 30) for e in (advice.wakes if advice else [])]
                result["offers"] = [offer(p, paths, bool(advice.plans)) for p, paths in self.offers]
            return result


def flight_state(i, follower, trail):
    s, goal = follower.flight.state, follower.flight.target
    trend = 0 if abs(goal.altitude - s.altitude) < 30 else math.copysign(1, goal.altitude - s.altitude)
    return {
        "id": i, "type": follower.flight.type.code, "x": s.x / NM, "y": s.y / NM, "heading": s.heading,
        "level": s.altitude / FT / 100, "goal": goal.altitude / FT / 100, "trend": trend, "speed": s.speed / KT,
        "busy": bool(follower.vector or follower.waiting),
        "trail": [[round(x / NM, 2), round(y / NM, 2)] for x, y in trail[-60:]],
    }  # fmt: skip


def too_close(sim):
    """Pairs that are below both minima now."""
    states, minima = {i: f.flight.state for i, f in sim.followers.items()}, sim.settings.minima
    return [
        [i, j]
        for (i, a), (j, b) in combinations(states.items(), 2)
        if math.hypot(a.x - b.x, a.y - b.y) < minima.horizontal and abs(a.altitude - b.altitude) < minima.vertical - 1
    ]


def line(path):
    return [[round(x / NM, 2), round(y / NM, 2)] for x, y in path[::5, :2]]


def wake(e, now):
    return {"by": e.generator, "to": e.follower, "at": now + e.start, "age": e.age, "strength": e.strength}


def offer(plan, paths, safe):
    return {
        "wakes": [wake(e, 0) for e in plan.wakes],
        "orders": [{"id": i, "text": spanish(m), "radio": m.text} for i, m in plan.manoeuvres.items()],
        "delay": plan.delay, "cost": plan.cost, "safe": safe, "quick": plan.needs_quick_pilots, "reason": plan.reason,
        "closest": None if math.isinf(plan.closest) else plan.closest / NM,
        "paths": {i: line(p) for i, p in paths.items()},
    }  # fmt: skip


def spanish(m):
    c = m.clearance
    if m.kind == "heading":
        side = "derecha" if "right" in m.text else "izquierda"
        heading = round(math.degrees(c.heading)) % 360 or 360
        return f"girar a la {side} a rumbo {heading:03d} y volver a la ruta tras {m.hold:.0f} s"
    if m.kind == "level":
        verb = {"climb": "subir a", "descend": "bajar a", "stay": "quedarse en"}[m.text.split()[0]]
        return f"{verb} FL{c.altitude / FT / 100:03.0f}"
    return f"volar a Mach {c.mach:.2f}" if c.mach is not None else f"volar a {c.speed / KT:.0f} kt"


def event(kind, name, manoeuvre):
    what = spanish(manoeuvre) if manoeuvre else ""
    return {
        "problem": "Conflicto detectado",
        "order": f"Orden a {name}: {what}",
        "started": f"El piloto de {name} empieza la maniobra",
        "back": f"{name} ya está otra vez en su ruta",
        "unable": f"{name} no puede cumplir la orden: {what}",
        "ignored": "Sigues sin hacer nada",
        "rejected": "Propuesta rechazada",
    }[kind]


def new_player(name, seed):
    if name != "random":
        return Player(scenarios.ALL[name](), name, seed)
    from stress_test import random_traffic

    while True:  # the next one where nobody starts too near
        traffic = random_traffic(np.random.default_rng(seed), True)
        states = [f.state for f in traffic.flights.values()]
        if all(math.hypot(a.x - b.x, a.y - b.y) > 12 * NM for a, b in combinations(states, 2)):
            return Player(traffic, f"random {seed}", seed)
        seed += 1


# --- Recorded traffic ---


class Recording:
    """Loads the recording the first time, and remembers the moments already calculated."""

    def __init__(self):
        self.lock, self.recorded, self.done = threading.Lock(), None, {}
        self.advised = {}  # {(moment, a, b): proposal}

    def _load(self):
        import pandas as pd
        import torch
        from real_traffic_report import load

        from atc_advisor.prediction.routes import RouteMemory
        from atc_advisor.prediction.wind import from_table
        from atc_advisor.ui.recorded import Recorded

        models = {level: ROOT / "outputs" / "approved_20261228_seasons" / f"chooser_{level}.pt" for level in ("95", "99")}
        missing = [str(p.relative_to(ROOT)) for p in (RECORDING, *models.values()) if not p.exists()]
        if missing:
            raise FileNotFoundError(f"missing files: {', '.join(missing)}")
        south, north, west, east = REGION
        data = pd.read_csv(RECORDING)
        data = data[data.lat.between(south, north) & data.lon.between(west, east)]
        tracks, names = load([io.StringIO(data.to_csv(index=False))])
        memory = RouteMemory(tracks, names)
        numbers, book = self._routes()
        wind = None
        if WINDS.exists():
            table = pd.read_csv(WINDS)
            near = table.lat.between(south - 2, north + 2) & table.lon.between(west - 2, east + 2)
            wind = from_table(table[near & table.time.between(data.time.min() - 5400, data.time.max())])
        # Our own files: loading a model from somebody else this way would not be safe.
        predictors = {k: torch.load(p, weights_only=False).remember(memory, book, wind) for k, p in models.items()}
        types = {str(i): t for i, t in zip(data.id, data.type) if isinstance(t, str)}
        self.recorded = Recorded(tracks, names, predictors, types, numbers, wind)
        self.first = math.ceil((self.recorded.start + WARM_UP) / 10) * 10
        self.last = int(self.recorded.end // 10) * 10 - 300  # the end is needed to judge the alerts

    def _routes(self):
        """The flight numbers of the day, and the book with the days before. Both only for the region."""
        import pandas as pd
        from route_book_report import flight_numbers

        from atc_advisor.prediction.route_book import RouteBook

        tables, (south, north, west, east) = {}, REGION
        for file in sorted(RECORDING.parent.glob("routes_*.csv.gz")):
            if file.name > ROUTES:
                continue
            small = file.with_name(f"screen_{file.name}")  # the first time takes a minute: keep the result
            if not small.exists():
                parts = pd.read_csv(file, dtype={"flight": str, "id": str}, keep_default_na=False, chunksize=1_000_000)
                near = [t[t.lat.between(south - 1, north + 1) & t.lon.between(west - 1, east + 1)] for t in parts]
                pd.concat(near).to_csv(small, index=False)
            tables[file.name] = pd.read_csv(small, dtype={"flight": str, "id": str}, keep_default_na=False)
        if len(tables) < 2 or ROUTES not in tables:
            raise FileNotFoundError(f"missing files: {ROUTES} and the ones of some day before (examples/import_routes.py)")
        today = tables.pop(ROUTES)

        def numbers(names, when):
            return flight_numbers(names, today, when)

        return numbers, RouteBook(tables.values())

    def moment(self, seconds):
        with self.lock:
            if self.recorded is None:
                self._load()
            when = min(self.first + 10 * round(seconds / 10), self.last)
            if when not in self.done:
                self.done[when] = self._pack(when)
            return self.done[when]

    def proposal(self, seconds, a, b):
        """What the resolver proposes for a red alert that is on the screen."""
        from atc_advisor.ui.recorded import offers

        with self.lock:
            if self.recorded is None:
                self._load()
            when = min(self.first + 10 * round(seconds / 10), self.last)
            if (when, a, b) not in self.advised:
                self.advised[when, a, b] = self.recorded.proposal(when, a, b)
            found = self.advised[when, a, b]
        if found is None:
            return {"message": "Ya no hay alerta roja entre estos dos", "offers": []}
        advice, paths = found
        degrees = lambda line: [[round(math.degrees(v), 4) for v in p] for p in line]  # noqa: E731
        return {
            "message": "" if advice.plans or advice.least_bad else "No encuentra ninguna maniobra que ayude: decide el controlador",
            "offers": [
                offer(p, {}, bool(advice.plans)) | {"holds": p.holds, "less": LESS_ROOM in p.reason, "paths": {i: degrees(q) for i, q in lines.items()}}
                for p, lines in zip(offers(advice), paths)
            ],
        }  # fmt: skip

    def _pack(self, when):
        aircraft, alerts = self.recorded.moment(when)
        degrees = lambda values: [round(math.degrees(v), 4) for v in values]  # noqa: E731
        return {
            "badClocks": self.recorded.wrong_clocks(when),
            "seconds": when - self.first, "length": self.last - self.first,
            "clock": time.strftime("%d/%m/%Y %H:%M:%S UTC", time.gmtime(when)),
            "aircraft": [
                {
                    "id": str(a["id"]), "type": a["type"], "number": a.get("number", ""), "lat": degrees([a["row"][1]])[0], "lon": degrees([a["row"][2]])[0],
                    "level": a["row"][3] / FT / 100, "goal": goal(a["row"]), "speed": a["row"][4] / KT, "track": a["row"][5],
                    "climb": a["row"][6] / FT * 60, "path": None if a["path"] is None else [degrees(p) for p in a["path"]],
                }
                for a in aircraft
            ],
            "alerts": {
                label: [
                    {"a": str(x["alert"].a), "b": str(x["alert"].b), "level": x["alert"].level, "start": x["alert"].start, "need": x["alert"].need}
                    | {k: x[k] | {"distance": x[k]["distance"] / NM, "height": x[k]["height"] / FT} for k in ("now", "really")}
                    for x in found
                ]
                for label, found in alerts.items()
            },
        }  # fmt: skip


def goal(row):
    """The level selected by the pilot, or None if it is not known."""
    return row[7] / FT / 100 if len(row) > 7 and math.isfinite(row[7]) else None


# --- Server ---


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port):
        super().__init__(("127.0.0.1", port), Handler)  # not visible from other computers
        self.recording, self.player = Recording(), new_player("crossing", 0)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/":
            return self._send((ROOT / "examples" / "screen.html").read_bytes(), "text/html; charset=utf-8")
        if url.path == "/simulation":
            return self._json(lambda: self.server.player.state(int(query.get("version", -1))))
        if url.path == "/recorded":
            return self._json(lambda: self.server.recording.moment(float(query.get("seconds", 0))))
        if url.path == "/proposal":
            return self._json(lambda: self.server.recording.proposal(float(query["seconds"]), query["a"], query["b"]))
        self.send_error(404)

    def do_POST(self):
        # Only this page can send JSON here: other web pages would need a permission we never give.
        if self.path != "/simulation" or self.headers.get("Content-Type") != "application/json":
            return self.send_error(404)
        order = json.loads(self.rfile.read(int(self.headers["Content-Length"])))

        def act():
            if order["do"] == "start":
                old, self.server.player = self.server.player, new_player(order["name"], int(order["seed"]))
                old.closed = True
            else:
                self.server.player.command(order)
            return {"ok": True}

        self._json(act)

    def _json(self, work):
        try:
            answer, status = work(), 200
        except Exception as error:
            traceback.print_exc()
            answer, status = {"error": f"{type(error).__name__}: {error}"}, 500
        self._send(json.dumps(answer).encode(), "application/json", status)

    def _send(self, body, kind, status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except ConnectionError:  # the page was closed
            pass

    def log_message(self, *args):
        pass


def main(port=8765, browser=1):
    server = Server(port)
    address = f"http://127.0.0.1:{port}"
    print(f"Screen ready: {address}   (Ctrl+C to close it)", flush=True)
    if browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
