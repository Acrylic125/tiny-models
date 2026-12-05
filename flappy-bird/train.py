#!/usr/bin/env python3
"""Hill climbing on a single neuron: s = w_dv*dv + w_dy*dy + w_dx*dx, flap if s > 0."""
import random

from env import evaluate

SIGMA = 0.01
ITERATIONS = 1000
TRAIN_SEEDS = list(range(20))
TEST_SEEDS = list(range(10_000, 10_100))  # never used during training

rng = random.Random(0)  # separate from the game's global random, which episodes reseed

best = [rng.uniform(-1, 1) for _ in range(3)]
best_cost = evaluate(best, TRAIN_SEEDS)
print(f"never flap (all weights 0): train cost {evaluate([0, 0, 0], TRAIN_SEEDS):.3f}")
print(f"start  w={[round(w, 3) for w in best]}  cost {best_cost:.3f}")

for i in range(1, ITERATIONS + 1):
    candidate = [w + SIGMA * rng.gauss(0, 1) for w in best]
    cost = evaluate(candidate, TRAIN_SEEDS)
    if cost <= best_cost:
        best, best_cost = candidate, cost
    if i % 50 == 0:
        print(f"iter {i:4d}  cost {best_cost:.3f}  w={[round(w, 3) for w in best]}")

print(f"\nfinal weights (dv, dy, dx): {[round(w, 3) for w in best]}")
print(f"train cost {best_cost:.3f}   test cost (100 fresh starts) {evaluate(best, TEST_SEEDS):.3f}")
