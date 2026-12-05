# Initial model: one neuron, hill climbing

A single neuron that learns to fly the bird to the center of the next gap. No hidden layers and **no bias**. The goal is to see how far one weighted sum can go.

## Input

Three numbers per decision step, one decision per game frame:

- `dx`: horizontal distance from the bird to the center of the next pipe.
- `dy`: bird height minus the gap's center height (positive means the bird is below the center).
- `dv`: the bird's current vertical velocity.

Scale them to roughly [-1, 1] so no single input swamps the others. The current scaling is:

- `dv / 30`
- `dy / (HEIGHT / 2)`
- `dx / WIDTH`

## Neural network

One neuron, no hidden layers and no bias:

```
s = w_dv·dv + w_dy·dy + w_dx·dx
```

Weights are initialized uniformly in [-1, 1].

## Output

- `s > 0`: flap (1).
- `s ≤ 0`: don't flap (0).

The sum can be negative, and that just means "don't flap".

## Episode

- Start at a random height from 0.2 to 0.8 of the screen, with velocity 0 and a random gap position for the first pipe.
- Run one decision per frame until the end of the next pipe, which is a fixed number of steps (73 with the current game constants).
- **Cost per step** is `|dy| / HEIGHT`, so lower is better. The center of the gap is the target.
- If the bird crashes, every remaining step (including the crash step) is charged the maximum cost of 1, so dying early can never look good.
- The cost of an episode is the sum over its steps, reported as the mean over the fixed episode length so it lies in [0, 1].
- Every episode is seeded, so the same seed gives the same start height and gap position.

## Training: hill climbing

```
best = random weights
best_cost = average cost over 20 episodes     # one fixed set of 20 random starts

repeat 1000 times:
    candidate = best + sigma * randn(3)       # a trial copy with a small random nudge to each weight
    cost = average cost over the same 20 episodes
    if cost <= best_cost: best = candidate
```

- `sigma = 0.01`, 1000 iterations.
- Training uses no gradients and no backprop. It only compares costs, so the hard 0/1 flap doesn't cause a problem (the flap step has zero slope, so gradients through it would be 0).
- The direction is random and the step size `sigma` is fixed.
- The 20 training starts are fixed for the whole run (seeds 0–19). Ties are accepted (`<=`), so the search doesn't stall on a flat patch.
- At the end, test the final weights on 100 fresh random starts that were never used in training (seeds 10000–10099).

## Result

First run, plain-Python implementation (`env.py` and `train.py`):

| | Cost (lower is better) |
|---|---|
| Never flap (all weights 0) | 0.776 |
| Random starting weights | 0.320 |
| After 1000 iterations | **0.042** |
| 100 fresh test starts | 0.046 |

- The bird passes the first pipe in **100 of 100** fresh test starts.
- A cost of 0.042 means the bird sits on average about 2 rows from the gap center.
- The test cost is almost the same as the training cost, so it didn't overfit to the 20 training starts.

Final weights (`dv`, `dy`, `dx`): `[0.001, 0.953, -0.255]`.

- **`dv` went to ~0.** Velocity doesn't matter here. Flap when you're below the gap center is nearly enough.
- **`dy` is large and positive.** The bird flaps when it is below the gap center.
- **`dx` came out negative.** It acts as a stand-in for the bias we left out, because `dx` is never 0 and gives the neuron a constant-ish offset. The flap point moves to about `dy > 0.27·dx`, so the bird flaps a little below center rather than exactly at it.
- **Training stalled from about iteration 550.** With `sigma = 0.01`, almost no nudge helps near the optimum.

One weighted sum with one cutoff is enough to solve the game, which is the linear behavior this model was built to show.

## Why not backprop

The chain from weights to cost is `weights → sum → flap (0/1) → vy → y → dy → cost`. The cost `|dy|` is differentiable, but the hard flap is a staircase whose slope is 0 almost everywhere, so the gradient through it is 0 and the weights get no signal. Hill climbing never calculates slopes. It runs the game and compares the cost before and after a nudge, which works even through the staircase.

A differentiable alternative is a soft flap, `vy = vy_prev + sigmoid(s)·(FLAP_VELOCITY − vy_prev)`, with the game rewritten in tensors. That's a possible later experiment, with a mismatch between the soft training and the hard flap in the real game.

## Possible next steps

- Hidden layers, to find where one neuron stops being enough (for example with gaps that move).
- A population version of the search (evolution strategy, or a genetic algorithm), if hill climbing gets stuck.
- Refresh the 20 training starts every so often, if the test cost ever drifts far above the training cost.
