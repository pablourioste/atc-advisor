# Phase 4: conflict resolution optimizer

**Goal:** for each predicted conflict, propose a few safe and efficient manoeuvres. This is the phase closest to your previous experience.

The formulation is in [architecture and scope](../docs/02-architecture-and-scope.md#optimizer-formulation-first-version).

## Steps

1. **Detect** conflicts on the predicted trajectories, not only with constant velocity.
2. **Enumerate** a small set of manoeuvres for each aircraft in the conflict.
3. **Filter** with the separation check against *all* aircraft.
4. **Rank** by cost: extra distance, altitude change, number of aircraft moved.
5. **Improve** with CasADi/IPOPT or a mixed-integer model, and compare it with step 4.
6. **Repeat** every few seconds as a receding horizon, like MPC, with a penalty for changing previous advice.

## Test scenarios

| Scenario | What it tests |
|---|---|
| Two aircraft head-on | Basic detection |
| 90° crossing | Heading and speed solutions |
| Overtaking at the same level | A slow conflict |
| Climb through an occupied level | Vertical logic |
| Three aircraft meeting at one point | Solutions that create new conflicts |
| No conflict | No unnecessary suggestions |

## Tasks

- [ ] Write the scenarios as tests
- [ ] Enumeration solver
- [ ] Continuous or mixed-integer solver (`pip install -e ".[optimization]"`)
- [ ] A written reason for each suggestion

## Done when

- [ ] Every scenario ends without loss of separation, or with a clear "no solution" message
- [ ] No suggestion creates a new conflict
- [ ] Both solvers are compared in cost and time

## Check yourself

1. Why is the separation constraint not convex?
2. What does IPOPT guarantee, and what does it not?
3. How would you include the prediction uncertainty from phase 3?

Optional: reinforcement learning with bluesky-gym, compared with the optimizer.
