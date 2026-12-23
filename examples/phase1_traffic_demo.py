"""Phase 1: simulate traffic with straight legs, a climb and a turn, scan it with conflict.py
and save an animation.

Run from the project folder:  python examples/phase1_traffic_demo.py
Output: outputs/phase1_traffic.gif  (and outputs/phase1_traffic_frame.png, a still of the first loss of separation)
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

BACKGROUND, GRID, INK, MUTED = "#0f1720", "#263442", "#e8eef4", "#8a9aab"
TRAFFIC, ALERT = "#00b894", "#ff6b5e"
LABEL_SIDE = ("right", "left", "left", "right", "left")  # keeps the labels of crossing aircraft apart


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

    # Radar-style display: one dark scope, a side panel with the state of every aircraft.
    lim = np.abs(pos).max() * 1.12
    fig = plt.figure(figsize=(11, 6.2), facecolor=BACKGROUND)
    ax = fig.add_axes([0.0, 0.0, 0.62, 1.0], facecolor=BACKGROUND)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim))
    ax.set_aspect("equal")
    ax.axis("off")
    for radius in (15, 30, 45):
        ax.add_patch(plt.Circle((0, 0), radius, fill=False, color=GRID, lw=0.8))
        ax.text(0, radius + 0.6, f"{radius} NM", color=MUTED, fontsize=8, ha="center")
    trails = [ax.plot([], [], "-", color=TRAFFIC, alpha=0.45, lw=1.4)[0] for _ in ids]
    dots = [ax.plot([], [], "s", color=TRAFFIC, ms=6)[0] for _ in ids]
    zones = [plt.Circle((0, 0), HORIZONTAL_MIN / NM / 2, fill=False, lw=1.2, color=TRAFFIC) for _ in ids]
    for zone in zones:
        ax.add_patch(zone)
    labels = [ax.text(0, 0, "", fontsize=9, color=INK, va="center", ha=side) for side in LABEL_SIDE]

    panel = {"family": "monospace", "transform": fig.transFigure}
    clock = fig.text(0.65, 0.88, "", color=INK, fontsize=20, **panel)
    status = fig.text(0.65, 0.80, "", fontsize=13, weight="bold", **panel)
    fig.text(0.65, 0.68, "FLIGHT   LEVEL  CLIMB", color=MUTED, fontsize=11, **panel)
    rows = [fig.text(0.65, 0.62 - 0.06 * n, "", color=INK, fontsize=12, **panel) for n in range(len(ids))]
    first = next((k for k, c in enumerate(now) if c), None)
    if ahead:
        (a, b), t = min(ahead.items(), key=lambda item: item[1])
        fig.text(0.65, 0.20, f"Predicted at t = 0 s:\n{a} / {b}\nseparation lost at {t:.0f} s", color=MUTED, fontsize=11, **panel)
    fig.text(0.65, 0.09, "Rings touch below 5 NM.\nLimits: 5 NM and 1000 ft.", color=MUTED, fontsize=9, **panel)

    def draw(k):
        in_conflict = {name for pair in now[k] for name in pair}
        for n, name in enumerate(ids):
            x, y = pos[n, k]
            color = ALERT if name in in_conflict else TRAFFIC
            trails[n].set_data(pos[n, : k + 1, 0], pos[n, : k + 1, 1])
            dots[n].set_data([x], [y])
            dots[n].set_color(color)
            zones[n].center = (x, y)
            zones[n].set_edgecolor(color)
            labels[n].set_position((x + (4 if LABEL_SIDE[n] == "left" else -4), y))
            labels[n].set_text(f"{name}\nFL{alt[n, k]:.0f}")
            climb = "  up" if FLEET[n].vertical_rate > 0 else "  --"
            rows[n].set_text(f"{name:<8} FL{alt[n, k]:.0f} {climb}")
            rows[n].set_color(color if name in in_conflict else INK)
        clock.set_text(f"t = {times[k]:3.0f} s")
        if now[k]:
            status.set_text("LOSS OF SEPARATION")
            status.set_color(ALERT)
        else:
            status.set_text("SEPARATION OK")
            status.set_color(TRAFFIC)

    outputs = Path(__file__).parents[1] / "outputs"
    outputs.mkdir(exist_ok=True)
    animation = FuncAnimation(fig, draw, frames=len(times), interval=60)
    animation.save(outputs / "phase1_traffic.gif", writer=PillowWriter(fps=12), dpi=80)
    draw(first if first is not None else 0)
    fig.savefig(outputs / "phase1_traffic_frame.png", dpi=150)
    print(f"Saved {outputs / 'phase1_traffic.gif'}")


if __name__ == "__main__":
    main()
