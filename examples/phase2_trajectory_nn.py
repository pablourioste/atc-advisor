"""Phase 2: a first neural network that predicts where an aircraft will be.

Input:  12 noisy positions, one every 5 s.
Output: the position 60 s after the last one.

The network is compared with a constant-velocity prediction. Each simulated
flight gives one sample, so no flight is in both the training and test sets.

Run from the project folder:  python examples/phase2_trajectory_nn.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

DT = 5.0  # seconds between positions
N_PAST = 12  # positions the network sees
N_AHEAD = 12  # steps ahead to predict (60 s)
NOISE = 20.0  # position noise [m]
SCALE = 10_000.0  # metres; keeps the network's numbers close to 1
EPOCHS = 300


def simulate_flights(n, rng):
    """Half of the flights go straight and half turn at a constant rate."""
    steps = N_PAST + N_AHEAD
    speed = rng.uniform(180, 250, n)
    heading = rng.uniform(0, 2 * np.pi, n)
    turning = rng.random(n) < 0.5
    turn_rate = np.where(turning, np.radians(rng.uniform(-1.5, 1.5, n)), 0.0)

    angle = heading[:, None] + turn_rate[:, None] * DT * np.arange(steps)
    velocity = speed[:, None, None] * np.stack([np.sin(angle), np.cos(angle)], axis=-1)
    track = np.cumsum(velocity * DT, axis=1)  # (flights, steps, 2)

    past = track[:, :N_PAST] + rng.normal(0, NOISE, (n, N_PAST, 2))
    return past, track[:, -1], turning


def to_aircraft_frame(past, future):
    """Put the last position at the origin and the direction of flight on +x.

    Then a turn looks the same wherever it happens, which makes learning easier.
    """
    origin = past[:, -1]
    direction = past[:, -1] - past[:, -4]
    angle = np.arctan2(direction[:, 1], direction[:, 0])
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], axis=1)
    past_local = np.einsum("nij,ntj->nti", rotation, past - origin[:, None])
    future_local = np.einsum("nij,nj->ni", rotation, future - origin)
    return past_local, future_local


def constant_velocity(past):
    """Baseline: continue with the average velocity of the last 3 steps."""
    velocity = (past[:, -1] - past[:, -4]) / (3 * DT)
    return past[:, -1] + velocity * N_AHEAD * DT


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    # 1. Data
    x_train, y_train = to_aircraft_frame(*simulate_flights(8000, rng)[:2])
    past, future, turning = simulate_flights(2000, rng)
    x_test, y_test = to_aircraft_frame(past, future)

    def to_tensor(array):
        flat = array.reshape(len(array), -1) / SCALE
        return torch.tensor(flat, dtype=torch.float32)

    inputs, targets = to_tensor(x_train), to_tensor(y_train)

    # 2. Model: 24 numbers in, 2 numbers out
    model = nn.Sequential(
        nn.Linear(2 * N_PAST, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, 2),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_function = nn.MSELoss()

    # 3. Training
    losses = []
    for epoch in range(EPOCHS):
        total = 0.0
        for batch in torch.randperm(len(inputs)).split(256):
            prediction = model(inputs[batch])  # forward pass
            loss = loss_function(prediction, targets[batch])
            optimizer.zero_grad()  # forget the old gradients
            loss.backward()  # compute the new gradients
            optimizer.step()  # update the weights
            total += loss.item() * len(batch)
        losses.append(total / len(inputs))
        if (epoch + 1) % 50 == 0:
            print(f"epoch {epoch + 1:3d}  training loss {losses[-1]:.2e}")

    # 4. Evaluation on flights that the network has never seen
    model.eval()
    with torch.no_grad():
        y_network = model(to_tensor(x_test)).numpy() * SCALE
    y_baseline = constant_velocity(x_test)

    def error(prediction):
        return np.linalg.norm(prediction - y_test, axis=1)

    print("\nMean position error 60 s ahead [m]")
    print(f"{'':10s}{'constant velocity':>20s}{'network':>12s}")
    for label, mask in [("straight", ~turning), ("turning", turning)]:
        print(f"{label:10s}{error(y_baseline)[mask].mean():20.0f}{error(y_network)[mask].mean():12.0f}")

    # 5. Plots
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
    left.semilogy(losses)
    left.set(xlabel="Epoch", ylabel="Training loss (MSE)", title="Learning curve")
    example = int(np.argmax(np.where(turning, np.abs(y_test[:, 1]), 0)))
    right.plot(*(x_test[example].T / 1000), "k.-", label="past")
    right.plot(*(y_test[example] / 1000), "ko", markersize=10, fillstyle="none", label="true future")
    right.plot(*(y_baseline[example] / 1000), "s", label="constant velocity")
    right.plot(*(y_network[example] / 1000), "^", label="network")
    right.set(xlabel="Forward [km]", ylabel="Left [km]", title="Sharpest test turn")
    right.axis("equal")
    right.legend()
    fig.tight_layout()
    output = Path(__file__).parents[1] / "outputs" / "phase2_result.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=150)
    print(f"\nPlot saved to {output}")


if __name__ == "__main__":
    main()
