# Phase 0: documentation

**Goal:** understand the problem well enough to explain it, and agree on what will and will not be built.

## Tasks

- [ ] Read the [domain primer](../docs/01-domain-primer.md)
- [ ] Read [architecture and scope](../docs/02-architecture-and-scope.md) and change what you disagree with
- [ ] Read [considerations](../docs/03-considerations.md)
- [ ] Read the abstract, introduction and conclusions of the AI4ATM review ([references](../docs/04-references.md))
- [ ] Verify the values marked "to verify" in the primer
- [ ] Draw a two-aircraft conflict by hand and compute its closest point of approach
- [ ] Write the first learning log entry

## Done when

- [ ] You can explain the whole pipeline in two minutes without notes
- [ ] The core scope is accepted and written down

## Check yourself

1. Two aircraft are 3 NM apart horizontally and 1000 ft apart vertically at FL350 with RVSM. Is separation lost?
2. Why does the network not decide the manoeuvres?
3. Why is a constant-velocity prediction a strong competitor in cruise?

## Notes i have learned so far....

1. No
2. The neural network does not decide the manoeucvres because would need expert labels or reinforcement learning. We split the problem into solid optimization trajecotry proposal based with fast computation of trajectories based with machine learning.
3. Because is a really solid solution.