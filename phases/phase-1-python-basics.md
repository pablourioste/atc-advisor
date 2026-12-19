# Phase 1: Python basics and libraries

**Goal:** be comfortable with the few libraries that this project uses. Run [`examples/phase1_python_basics.py`](../examples/phase1_python_basics.py) first.

## Cheat sheet

### Python

```python
speeds = [230.0, 245.0, 210.0]
fast = [v for v in speeds if v > 220]         # list comprehension
state = {"id": "IBE123", "alt": 10668.0}      # dictionary
for i, v in enumerate(speeds):                # index and value
    print(f"{i}: {v:.1f} m/s")                # f-string

from dataclasses import dataclass

@dataclass
class Aircraft:                               # similar to a C++ struct
    id: str
    x: float
    y: float
```

Watch out, coming from C++: `b = a` does not copy a list or an array (use `a.copy()`), blocks are defined by indentation, and `**` is the power operator.

### NumPy: arrays and vector maths

```python
import numpy as np
t = np.arange(0, 60, 5)                  # 0, 5, ..., 55
p = np.zeros((10, 2))                    # 10 points, x and y
p.shape                                  # (10, 2): always check shapes
p[:, 0]                                  # all x values
p[-1]                                    # last point
np.linalg.norm(p, axis=1)                # length of each row
np.stack([a, b], axis=-1)                # join arrays on a new axis
p + np.array([100.0, 0.0])               # broadcasting: added to every row
rng = np.random.default_rng(0)           # reproducible random numbers
```

### pandas: tables

```python
import pandas as pd
df = pd.read_csv("data/flights.csv")
df.head(); df.describe(); df.isna().sum()
df[df["alt"] > 9000]
df.groupby("flight_id")["speed"].mean()
df.sort_values(["flight_id", "time"])
```

### Matplotlib: plots

```python
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
ax.plot(x, y, label="track")
ax.set_xlabel("East [km]"); ax.axis("equal"); ax.legend()
fig.savefig("outputs/track.png", dpi=150)
```

### pytest: tests

```python
def test_distance():
    assert distance((0, 0), (3, 4)) == 5
```

### Git, day by day

```powershell
git status
git add -p
git commit -m "Add simple traffic simulator"
git push
```

## Tasks

- [ ] Run the example and change the headings and speeds
- [ ] Write a simulator in `src/atc_advisor/data/` that moves N aircraft at constant velocity
- [ ] Add a constant-rate turn
- [ ] Save the result as a pandas table and plot it
- [ ] Write two tests, for example "an aircraft flying north does not change x"
- [ ] Use `conflict.py` to find conflicts in your simulated traffic

## Done when

- [ ] One command simulates and plots at least 5 aircraft
- [ ] Your tests pass

## Check yourself

1. What is the shape of an array with 20 aircraft, 12 time steps and 2 coordinates?
2. Why is `b = a` dangerous with NumPy arrays?
3. What does `axis=1` mean in `np.linalg.norm(p, axis=1)`?
