"""Find the conflicts of the six scenarios, and show how much the unknown weight matters.

Run from the project folder:  python examples/scenarios_report.py   (needs `pip install openap`)
"""

import time

from atc_advisor import scenarios
from atc_advisor.separation import find_conflicts
from atc_advisor.units import NM

print(f"{'scenario':15s}{'pair':12s}{'from [s]':>9s}{'to [s]':>8s}{'closest [NM]':>14s}")
began = time.perf_counter()
for name, build in scenarios.ALL.items():
    conflicts = find_conflicts(build())
    for c in conflicts:
        print(f"{name:15s}{c.a + '-' + c.b:12s}{c.start:9.0f}{c.end:8.0f}{c.distance / NM:14.2f}")
    if not conflicts:
        print(f"{name:15s}none")
print(f"All six, 10 minutes ahead each: {time.perf_counter() - began:.1f} s")

print("\nclimb_through with other weights")
for tonnes in (55, 60, 65, 70):
    conflicts = find_conflicts(scenarios.climb_through(mass=tonnes * 1000))
    text = ", ".join(f"{c.start:.0f} to {c.end:.0f} s, {c.distance / NM:.2f} NM" for c in conflicts) or "none"
    print(f"  {tonnes} t: {text}")
