# Phase 3: trajectory prediction

**Goal:** turn the phase 2 example into a reusable predictor for several aircraft, in 3D, with an honest evaluation.

## Steps

1. **Data.** Use your phase 1 simulator with straight flight, turns, climbs and speed changes. Add sensor noise.
2. **Samples.** Input: the last 60 s. Output: positions 30, 60 and 120 s ahead. Use coordinates relative to the aircraft's current position and heading.
3. **Split by flight** into train, validation and test.
4. **Baselines.** Constant velocity, then constant turn rate.
5. **Models.** Start with the MLP from phase 2, then try an LSTM or GRU. Try a Transformer only if there is a reason.
6. **Evaluate** by horizon and by type of motion (straight, turn, climb).
7. **Uncertainty.** Measure the error distribution, and use it as an extra margin in conflict detection.

## Optional: real data

- OpenSky REST: save live states for a small box, for example around Barcelona. Read the limits in [references](../docs/04-references.md) first.
- OpenSky Trino: historical data, after an application.
- BlueSky: more realistic simulated aircraft.

Clean real data before training: remove duplicates, split tracks at long gaps, resample to a fixed step, and drop impossible jumps.

## Tasks

- [ ] `src/atc_advisor/prediction/baseline.py`
- [ ] `src/atc_advisor/prediction/model.py` and a training script
- [ ] An evaluation table and one plot of good and bad predictions
- [ ] A short note about where the network is worse than the baseline

## Done when

- [ ] The same test flights are used for every model
- [ ] The network beats the best baseline on turns, or you can explain why it does not
- [ ] `predict(history) -> future positions` works for several aircraft

## Check yourself

1. Why is a random split by row misleading?
2. Why use relative coordinates instead of latitude and longitude?
3. What can a network know about a turn that has not started yet?
