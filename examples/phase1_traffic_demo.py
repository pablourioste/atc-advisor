"""Phase 1: simulate traffic with straight legs, a climb and a turn, scan it with conflict.py
and save an animation.

Run from the project folder:  python examples/phase1_traffic_demo.py
Output: outputs/phase1_traffic.gif  (and outputs/phase1_traffic_frame.png, a still of the worst moment)
"""

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from atc_advisor.conflict import HORIZONTAL_MIN, time_to_conflict
from atc_advisor.data.simulator import Aircraft, simulate_traffic
from atc_advisor.units import FPM, FT, KT, NM

DURATION = 600.0  # s
DT = 5.0  # s between frames of the simulation


def make_aircraft(name, east_nm, north_nm, level, speed_kt, heading_deg, climb_fpm=0.0, turn_deg_s=0.0):
    """Convert the pilot-friendly units to SI, once, at the input."""
    return Aircraft(
        id=name,
        position=np.array([east_nm * NM, north_nm * NM, level * 100 * FT]),
        speed=speed_kt * KT,
        heading=np.radians(heading_deg),
        vertical_rate=climb_fpm * FPM,
        turn_rate=np.radians(turn_deg_s),
    )


FLEET = [
    make_aircraft("IBE123", -40, 0, 350, 450, 90),
    make_aircraft("VLG456", 0, -38, 350, 440, 0),
    make_aircraft("RYR789", 30, 30, 370, 430, 225),
    make_aircraft("TAP001", -35, 25, 330, 420, 120, turn_deg_s=-0.4),  # slow left turn
    make_aircraft("AEA22", 50, -12, 310, 400, 270, climb_fpm=1500),  # climbs through FL350
]


def find_conflicts(frame, look_ahead):
    """Pairs in conflict within look_ahead seconds, using the states of one time step."""
    found = {}
    for (_, a), (_, b) in combinations(frame.iterrows(), 2):
        t = time_to_conflict(
            a[["x", "y", "alt"]].to_numpy(float),
            a[["vx", "vy", "vz"]].to_numpy(float),
            b[["x", "y", "alt"]].to_numpy(float),
            b[["vx", "vy", "vz"]].to_numpy(float),
            look_ahead=look_ahead,
        )
        if t is not None:
            found[(a["id"], b["id"])] = t
    return found


def main():
    times = np.arange(0, DURATION + DT, DT)
    table = simulate_traffic(FLEET, times)
    ids = [aircraft.id for aircraft in FLEET]

    # Per time step: which pairs have lost separation now, and which will within 10 minutes.
    now = [find_conflicts(frame, 1.0) for _, frame in table.groupby("time")]
    ahead = find_conflicts(table[table["time"] == 0], DURATION)

    print("Predicted at t = 0 (constant velocity, so turning aircraft are approximations):")
    for (a, b), t in ahead.items():
        print(f"  {a}-{b}: separation lost in {t:.0f} s")
    if not ahead:
        print("  none")
    print("Separation actually lost during the simulation:")
    for k, conflicts in enumerate(now):
        for pair in conflicts:
            print(f"  t = {times[k]:.0f} s: {pair[0]}-{pair[1]}")

    # Arrays of shape (aircraft, time, coordinate), easy to index per frame.
    pos = np.stack([table[table["id"] == i][["x", "y"]].to_numpy() for i in ids]) / NM
    alt = np.stack([table[table["id"] == i]["alt"].to_numpy() for i in ids]) / FT / 100  # flight levels

    lim = np.abs(pos).max() * 1.08
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    colors = plt.cm.tab10(np.arange(len(ids)))
    trails = [ax.plot([], [], "-", color=c, alpha=0.5, lw=1.5)[0] for c in colors]
    dots = [ax.plot([], [], "o", color=c, ms=7)[0] for c in colors]
    zones = [plt.Circle((0, 0), HORIZONTAL_MIN / NM / 2, fill=False, ls=":", lw=1, color=c) for c in colors]
    labels = [ax.text(0, 0, "", fontsize=8, color=c) for c in colors]
    for zone in zones:
        ax.add_patch(zone)
    title = ax.set_title("")
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="East [NM]", ylabel="North [NM]")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)

    def draw(k):
        in_conflict = {name for pair in now[k] for name in pair}
        for n, name in enumerate(ids):
            x, y = pos[n, k]
            trails[n].set_data(pos[n, : k + 1, 0], pos[n, : k + 1, 1])
            dots[n].set_data([x], [y])
            zones[n].center = (x, y)
            zones[n].set_edgecolor("red" if name in in_conflict else colors[n])
            labels[n].set_position((x + 1.5, y + 1.5))
            labels[n].set_text(f"{name}\nFL{alt[n, k]:.0f}")
        status = "LOSS OF SEPARATION " + ", ".join("-".join(p) for p in now[k]) if now[k] else "separation OK"
        title.set_text(f"t = {times[k]:3.0f} s   {status}")
        title.set_color("red" if now[k] else "black")

    outputs = Path(__file__).parents[1] / "outputs"
    outputs.mkdir(exist_ok=True)
    animation = FuncAnimation(fig, draw, frames=len(times), interval=60)
    animation.save(outputs / "phase1_traffic.gif", writer=PillowWriter(fps=15), dpi=80)
    worst = max(range(len(times)), key=lambda k: len(now[k]))
    draw(worst)
    fig.savefig(outputs / "phase1_traffic_frame.png", dpi=110)
    print(f"Saved {outputs / 'phase1_traffic.gif'}")


if __name__ == "__main__":
    main()
