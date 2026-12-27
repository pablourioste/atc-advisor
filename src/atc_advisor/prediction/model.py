"""A small network that corrects the constant-velocity prediction.

    prediction = constant velocity + correction(last 60 s)

With `intent=True` it also knows the altitude that the pilot has selected, when the aircraft
sends it, and the physics stops the climb at that altitude.

The last layer starts at zero, so before training the model IS the physics, and training can only
move it away when the data asks for it. Left and right are mirror images, and the network is
built so that it always respects that: it is evaluated on the flight and on its reflection.
"""

import numpy as np
import torch
from torch import nn

from .windows import HORIZONS, N_PAST, constant_velocity, physics

# Typical sizes, to give the network numbers close to 1.
FEATURE_SCALE = torch.tensor([5000.0, 500.0, 300.0, 10.0, 0.2, 5.0])
MIRROR = torch.tensor([1.0, -1.0, 1.0, 1.0, -1.0, 1.0])  # y and track change sign
MIRROR_OUT = torch.tensor([1.0, -1.0, 1.0])
N_EXTRA = {False: 2, True: 5}  # speed, altitude; selected altitude: known or not, difference (fine and coarse)
MOVING = 1.5  # m/s (300 ft/min): faster than this it climbs or descends
LEVEL = 1.0  # m/s (200 ft/min): slower than this it is level
AT = 15.24  # m (50 ft): this close to the selected altitude, the aircraft is at it
TARGET_SCALE = torch.tensor([1000.0, 1000.0, 300.0])


class Corrector(nn.Module):
    def __init__(self, hidden=128, intent=False):
        super().__init__()
        self.intent = intent
        self.net = nn.Sequential(
            nn.Linear(N_PAST * 6 + N_EXTRA[intent], hidden),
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


def uses_intent(net):
    return getattr(net, "intent", False)  # networks saved before this existed do not have it


def inputs(windows, intent=False):
    """Scaled inputs. Positions are given as the difference with constant velocity backwards."""
    past = windows.past.copy()
    speed = past[:, -1, 3]
    seconds = -10.0 * np.arange(N_PAST - 1, -1, -1)
    past[:, :, 0] -= speed[:, None] * seconds
    past[:, :, 3] -= speed[:, None]
    past = torch.tensor(past, dtype=torch.float32) / FEATURE_SCALE
    extra = np.column_stack([(speed - 230) / 30, (windows.altitude - 10500) / 1500])
    if intent:
        left = np.full(len(windows), np.nan) if windows.intent is None else windows.intent
        known, left = ~np.isnan(left), np.nan_to_num(left)
        extra = np.column_stack([extra, known, np.clip(left, -600, 600) / 300, np.clip(left, -4000, 4000) / 2000])
    return past, torch.tensor(extra, dtype=torch.float32)


def start_from(windows, intent):
    """The physics that the network corrects."""
    return physics(windows) if intent else constant_velocity(windows)


def targets(windows, intent=False):
    return torch.tensor(windows.future - start_from(windows, intent), dtype=torch.float32) / TARGET_SCALE


def predict(model, windows):
    """Return positions (examples, horizons, 3), like the baselines."""
    model.eval()
    with torch.no_grad():
        correction = model(*inputs(windows, uses_intent(model))) * TARGET_SCALE
    result = start_from(windows, uses_intent(model)) + correction.numpy().astype(float)
    return up_to_selected(result, windows) if uses_intent(model) else result


def up_to_selected(prediction, windows):
    """Keep the expected altitude between the present one and the one that the pilot has selected.

    A network trained with everybody predicts an average: some of the level aircraft will descend, so
    all of them seem to sink 100 ft. That is a good average, but between two aircraft 1000 ft apart
    it is a false alert. The ones that will get a new order are the business of the margins.

    The selected altitude can be a minute old. If the aircraft climbs or descends away from it and is
    more than 50 ft away, there is a newer one that we do not know, and nothing is limited: 83 to 100 % of
    them really leave. Closer than that it is only a bump or the end of the level-off: about 80 % stay
    (10 and 15 December 2026). If nothing is selected, or we do not know it, a level aircraft stays level.
    """
    if windows.intent is None:
        return prediction
    left = windows.intent[:, None]
    held = np.clip(prediction[:, :, 2], np.minimum(left, 0), np.maximum(left, 0))
    climb = windows.past[:, -1, 5][:, None]
    old = (np.abs(climb) > MOVING) & (left * climb <= 0) & (np.abs(left) > AT)
    free = np.where(np.isnan(left) & (np.abs(climb) < LEVEL), 0.0, prediction[:, :, 2])
    prediction[:, :, 2] = np.where(np.isnan(left) | old, free, held)
    return prediction


def train(train_set, validation_set, seed=0, epochs=60, patience=8, start=None, rate=1e-3, intent=False):
    """Train with early stopping: keep the weights that are best on the validation flights."""
    torch.manual_seed(seed)
    model = Corrector(intent=intent)
    if start is not None:
        model.load_state_dict(start.state_dict())
    # Huber: small errors count as squares, large ones linearly. A few surprises (a new order
    # from the controller, that nobody can predict) must not dominate the training.
    loss_function = nn.HuberLoss(delta=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=1e-4)
    x, extra = inputs(train_set, intent)
    y = targets(train_set, intent)
    vx, vextra, vy = *inputs(validation_set, intent), targets(validation_set, intent)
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
