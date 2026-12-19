"""Phase 1: move a few aircraft, find conflicts and plot the result.

Run from the project folder:  python examples/phase1_python_basics.py
Try: change headings, speeds and levels, or add an aircraft.
"""

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save plots to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from atc_advisor.conflict import closest_approach, time_to_conflict
from atc_advisor.units import FT, KT, NM

# id, east [NM], north [NM], flight level, speed [kt], heading [deg from north]
TRAFFIC = [
    ("IBE123", -40, 0, 350, 450, 90),
    ("VLG456", 0, -38, 350, 440, 0),
    ("RYR789", 30, 30, 370, 430, 225),
]

aircraft = {}
for name, east, north, level, speed, heading in TRAFFIC:
    angle = np.radians(heading)
    position = np.array([east * NM, north * NM, level * 100 * FT])
    velocity = np.array([speed * KT * np.sin(angle), speed * KT * np.cos(angle), 0.0])
    aircraft[name] = (position, velocity)

# 1. Simulate 8 minutes and store everything in a table.
times = np.arange(0, 481, 10)
rows = []
for name, (position, velocity) in aircraft.items():
    track = position + velocity * times[:, None]  # broadcasting: (49, 1) * (3,) -> (49, 3)
    for t, (x, y, z) in zip(times, track):
        rows.append({"id": name, "time": t, "x": x, "y": y, "alt": z})
table = pd.DataFrame(rows)
print(table.groupby("id").first())

# 2. Check each pair.
for a, b in combinations(aircraft, 2):
    t_cpa, distance = closest_approach(*aircraft[a], *aircraft[b])
    conflict = time_to_conflict(*aircraft[a], *aircraft[b])
    status = "no conflict" if conflict is None else f"CONFLICT in {conflict:.0f} s"
    print(f"{a}-{b}: closest {distance / NM:.1f} NM at {t_cpa:.0f} s -> {status}")

# 3. Plot.
fig, ax = plt.subplots(figsize=(6, 6))
for name, track in table.groupby("id"):
    ax.plot(track["x"] / NM, track["y"] / NM, label=name)
    ax.plot(track["x"].iloc[0] / NM, track["y"].iloc[0] / NM, "ko", markersize=4)
ax.set_xlabel("East [NM]")
ax.set_ylabel("North [NM]")
ax.set_title("Simulated tracks (dot = start)")
ax.axis("equal")
ax.grid(alpha=0.3)
ax.legend()
output = Path(__file__).parents[1] / "outputs" / "phase1_tracks.png"
output.parent.mkdir(exist_ok=True)
fig.savefig(output, dpi=150)
print(f"Plot saved to {output}")
