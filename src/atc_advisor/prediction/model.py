"""A small network that corrects the constant-velocity prediction.

    prediction = constant velocity + correction(last 60 s)

The last layer starts at zero, so before training the model IS the physics, and training can only
move it away when the data asks for it. Left and right are mirror images, and the network is
built so that it always respects that: it is evaluated on the flight and on its reflection.
"""

import numpy as np
import torch
from torch import nn

from .windows import HORIZONS, N_PAST, constant_velocity

# Typical sizes, to give the network numbers close to 1.
FEATURE_SCALE = torch.tensor([5000.0, 500.0, 300.0, 10.0, 0.2, 5.0])
MIRROR = torch.tensor([1.0, -1.0, 1.0, 1.0, -1.0, 1.0])  # y and track change sign
MIRROR_OUT = torch.tensor([1.0, -1.0, 1.0])
TARGET_SCALE = torch.tensor([1000.0, 1000.0, 300.0])


class Corrector(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_PAST * 6 + 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, len(HORIZONS) * 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, past, extra):
        """Scaled correction (examples, horizons, 3). It grows with the horizon."""
        one = self._raw(past, extra)
        other = self._raw(past * MIRROR, extra) * MIRROR_OUT
        return (one + other) / 2

    def _raw(self, past, extra):
        out = self.net(torch.cat([past.flatten(1), extra], dim=1))
        time = torch.tensor(HORIZONS, dtype=torch.float32)[None, :, None] / HORIZONS[0]
        return out.reshape(len(past), len(HORIZONS), 3) * time


def inputs(windows):
    """Scaled inputs. Positions are given as the difference with constant velocity backwards."""
    past = windows.past.copy()
    speed = past[:, -1, 3]
    seconds = -10.0 * np.arange(N_PAST - 1, -1, -1)
    past[:, :, 0] -= speed[:, None] * seconds
    past[:, :, 3] -= speed[:, None]
    past = torch.tensor(past, dtype=torch.float32) / FEATURE_SCALE
    extra = np.column_stack([(speed - 230) / 30, (windows.altitude - 10500) / 1500])
    return past, torch.tensor(extra, dtype=torch.float32)


def targets(windows):
    return torch.tensor(windows.future - constant_velocity(windows), dtype=torch.float32) / TARGET_SCALE


def predict(model, windows):
    """Return positions (examples, horizons, 3), like the baselines."""
    model.eval()
    with torch.no_grad():
        correction = model(*inputs(windows)) * TARGET_SCALE
    return constant_velocity(windows) + correction.numpy().astype(float)


def train(train_set, validation_set, seed=0, epochs=60, patience=8, start=None, rate=1e-3):
    """Train with early stopping: keep the weights that are best on the validation flights."""
    torch.manual_seed(seed)
    model = Corrector()
    if start is not None:
        model.load_state_dict(start.state_dict())
    # Huber: small errors count as squares, large ones linearly. A few surprises (a new order
    # from the controller, that nobody can predict) must not dominate the training.
    loss_function = nn.HuberLoss(delta=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=1e-4)
    x, extra = inputs(train_set)
    y = targets(train_set)
    vx, vextra, vy = *inputs(validation_set), targets(validation_set)
    best, best_weights, waited, history = float("inf"), None, 0, []
    for _ in range(epochs):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(x)).split(512):
            loss = loss_function(model(x[batch], extra[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        model.eval()
        with torch.no_grad():
            validation = loss_function(model(vx, vextra), vy).item()
        history.append((total / len(x), validation))
        if validation < best:
            best, waited = validation, 0
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited > patience:
                break
    model.load_state_dict(best_weights)
    return model, history
