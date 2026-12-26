"""Compare the simple (kinematic) and the realistic (point mass) A320 for the same clearance.

Prints how far apart both models are, and how much the assumed or unknown values matter.

Run from the project folder:  python examples/realistic_flight.py   (needs `pip install openap`)
Output: outputs/realistic_flight.pdf and .png
"""

import math
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from atc_advisor.atmosphere import G, speed_of_sound, uniform_wind
from atc_advisor.engine import Clearance, Flight, State
from atc_advisor.point_mass import Autopilot, PointMassFlight
from atc_advisor.units import FT, KT, NM

LEVEL, MACH, MASS = 35000 * FT, 0.76, 65000
TURN = Clearance(heading=math.radians(30))
CLIMB = Clearance(altitude=37000 * FT)
SPEED = MACH * speed_of_sound(LEVEL)
SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE = "#257de0", "#f47230"


def realistic(**options):
    values = dict(x=0, y=0, altitude=LEVEL, mach=MACH, heading=0, mass=MASS) | options
    return PointMassFlight.cruising("A320", **values)


def simple():
    return Flight.cruising("SIMPLE", State(0, 0, LEVEL, SPEED, 0))


def bank_angle(flight):
    """In degrees. The simple model has no bank in its state: it jumps to its lateral acceleration."""
    if isinstance(flight, Flight):
        return math.degrees(math.atan(flight.rates()[0] / G))
    return math.degrees(flight.state.bank)


def print_comparison():
    turned = realistic().clear(TURN).advance(120).state
    climbed = realistic().clear(CLIMB).advance(120).state

    def turn_change(other):
        return f"{math.hypot(other.x - turned.x, other.y - turned.y):8.0f} m"

    def climb_change(other):
        return f"{(other.altitude - climbed.altitude) / FT:+8.0f} ft"

    print("Change 120 s after the clearance, compared with the realistic A320 of 65 t\n")
    print("30 degree turn, distance between positions")
    print("  simple model            ", turn_change(simple().clear(TURN).advance(120).state))
    for rate in (2, 5):
        pilot = replace(Autopilot(), roll_rate=math.radians(rate))
        print(f"  roll rate {rate} deg/s       ", turn_change(realistic(autopilot=pilot).clear(TURN).advance(120).state))
    for bank in (15, 25):
        pilot = replace(Autopilot(), bank=math.radians(bank))
        print(f"  bank {bank} deg             ", turn_change(realistic(autopilot=pilot).clear(TURN).advance(120).state))
    wind = uniform_wind(math.radians(270), 50 * KT)
    print("  50 kt of wind           ", turn_change(realistic(wind=wind).clear(TURN).advance(120).state))
    print("Climb of 2000 ft, difference in altitude")
    print("  simple model            ", climb_change(simple().clear(CLIMB).advance(120).state))
    for mass in (55000, 70000):
        print(f"  mass {mass / 1000:.0f} t               ", climb_change(realistic(mass=mass).clear(CLIMB).advance(120).state))


def plot():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), facecolor=SURFACE, layout="constrained")
    track, bank, level = axes
    seconds = range(0, 241)
    for flight, color, name in ((simple(), ORANGE, "Simple"), (realistic(), BLUE, "Realistic A320")):
        turns = [flight.clear(TURN).advance(t) for t in seconds]
        climbs = [flight.clear(CLIMB).advance(t).state.altitude / FT for t in seconds]
        near = turns[:91]
        track.plot([f.state.x / NM for f in near], [f.state.y / NM for f in near], color=color, lw=2, label=name)
        angles = [bank_angle(f) for f in turns]
        bank.plot(seconds, angles, color=color, lw=2, label=name)
        level.plot(seconds, climbs, color=color, lw=2, label=name)
    track.set(xlabel="East [NM]", ylabel="North [NM]", title="30° right turn, first 90 s")
    bank.set(xlabel="Time [s]", ylabel="Bank [deg]", title="Bank during the turn", xlim=(0, 90))
    level.set(xlabel="Time [s]", ylabel="Altitude [ft]", title="Climb from FL350 to FL370")
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED)
        ax.title.set_color(INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, labelcolor=INK, loc="lower right" if ax is not bank else "upper right")

    output = Path(__file__).parents[1] / "outputs"
    output.mkdir(exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(output / f"realistic_flight.{extension}", dpi=150)
    print(f"\nPlot saved to {output / 'realistic_flight.pdf'} (and .png)")


if __name__ == "__main__":
    print_comparison()
    plot()
