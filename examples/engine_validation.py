"""Validate the closed-loop engine against an independent numerical integration, and plot one flight.

1. Convergence. During a turn with acceleration, Runge-Kutta 4 must approach the engine's exact
   solution, and its error must fall about 16 times each time the step is halved. A wrong
   formula in the engine would leave an error that stops falling.
2. A plot of one flight that receives three clearances at the same time.

Run from the project folder:  python examples/engine_validation.py
Output: outputs/engine_validation.pdf and .png
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from atc_advisor.engine import GENERIC_JET, G, Airspace, Clearance, Flight, State
from atc_advisor.units import FT, KT, NM

START = State(x=0.0, y=0.0, altitude=35000 * FT, speed=400 * KT, heading=0.0)
ORDER = Clearance(heading=math.radians(90), speed=450 * KT, altitude=36000 * FT)
CLEARED_AT = 30  # s
DURATION = 240  # s

SURFACE, INK, MUTED, GRID, BLUE = "#ffffff", "#191919", "#666666", "#e7e7e7", "#257de0"


def runge_kutta(state, k, a, duration, steps):
    """Integrate [x, y, V, h] numerically, without using any formula of the engine."""

    def derivative(s):
        return np.array([s[2] * math.sin(s[3]), s[2] * math.cos(s[3]), a, k / s[2]])

    s, dt = np.array([state.x, state.y, state.speed, state.heading]), duration / steps
    for _ in range(steps):
        k1 = derivative(s)
        k2 = derivative(s + dt / 2 * k1)
        k3 = derivative(s + dt / 2 * k2)
        k4 = derivative(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s


def print_convergence():
    duration = 60.0  # the turn and the acceleration are both still in progress
    k, a = G * math.tan(GENERIC_JET.bank), GENERIC_JET.acceleration
    exact = Flight.cruising("TEST", START).clear(ORDER).advance(duration).state
    print("Position difference after 60 s of turn with acceleration")
    print(f"{'RK4 step [s]':>13s}{'difference [m]':>17s}{'ratio':>8s}")
    previous = None
    for steps in (3, 6, 12, 24, 48):
        x, y = runge_kutta(START, k, a, duration, steps)[:2]
        error = math.hypot(x - exact.x, y - exact.y)
        ratio = f"{previous / error:8.1f}" if previous else ""
        print(f"{duration / steps:13.2f}{error:17.2e}{ratio}")
        previous = error


def fly():
    """Use the closed loop: fly straight, instruct, and continue."""
    traffic = Airspace([Flight.cruising("TEST", START)])
    before = traffic.run(CLEARED_AT, 1.0)
    traffic.clear("TEST", ORDER)
    after = traffic.run(DURATION - CLEARED_AT, 1.0)
    return before, after


def plot(before, after):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), facecolor=SURFACE, layout="constrained")
    track, level, speed = axes
    for table in (before, after):
        knots = np.hypot(table["vx"], table["vy"]) / KT
        track.plot(table["x"] / NM, table["y"] / NM, color=BLUE, lw=2)
        level.plot(table["time"], table["alt"] / FT, color=BLUE, lw=2)
        speed.plot(table["time"], knots, color=BLUE, lw=2)

    order = after.iloc[0]
    track.plot(order["x"] / NM, order["y"] / NM, "o", color=BLUE, ms=8)
    track.annotate(
        "clearance", (order["x"] / NM, order["y"] / NM), (8, -4), textcoords="offset points", color=MUTED
    )
    track.set(xlabel="East [NM]", ylabel="North [NM]", title="Track: heading 000 to 090")
    track.set_aspect("equal", adjustable="datalim")
    level.set(xlabel="Time [s]", ylabel="Altitude [ft]", title="Altitude: FL350 to FL360")
    speed.set(xlabel="Time [s]", ylabel="Speed [kt]", title="Speed: 400 to 450 kt")
    for ax, target in ((level, ORDER.altitude / FT), (speed, ORDER.speed / KT)):
        ax.axhline(target, color=MUTED, lw=1, ls="--", zorder=1)
        ax.annotate("target", (0, target), (0, -12), textcoords="offset points", color=MUTED)
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED)
        ax.title.set_color(INK)
        ax.spines[["top", "right"]].set_visible(False)

    output = Path(__file__).parents[1] / "outputs"
    output.mkdir(exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(output / f"engine_validation.{extension}", dpi=150)
    print(f"\nPlot saved to {output / 'engine_validation.pdf'} (and .png)")


if __name__ == "__main__":
    print_convergence()
    plot(*fly())
