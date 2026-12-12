# Initial model: small MLP, hill climbing

A small network that controls one paddle. It learns to keep the puck as far from its own goal as possible. The same network plays every seat: the board is rotated so the bot always sees itself as player 0, with its goal at the bottom.

## Rotation

The bot's view always has its own goal at the bottom, the same place player 1's goal sits on screen.

- Player `i` defends edge `2i`, which is player 1's goal rotated by `2πi / N`. Before the network runs, every input point and velocity is rotated by `-2πi / N`.
- The network's output is a target in that rotated view. It is rotated by `+2πi / N` back to world space before the game uses it.
- Slots are ordered around the board from the bot: slot `k` holds player `(i + k) mod N`. Slot 0 is always the bot.

## Input

70 numbers per decision step, one decision per game frame. All are in the bot's rotated view.

| Group | Numbers | Contents |
|---|---|---|
| Puck position | 2 | `(x, y)` |
| Puck velocity | 2 | `(dx, dy)` |
| Movable region | 10 | The bot's pentagon, in game order: origin, previous wall midpoint, goal `a`, goal `b`, next wall midpoint |
| Goals | 32 | 8 slots × 2 endpoints × `(x, y)` |
| Controller positions | 16 | 8 slots × `(x, y)`. Slot 0 is the bot's own paddle |
| Alive mask | 8 | Slot `k` is 1 if that slot holds a live player, else 0 |

Scale every input to roughly [-1, 1]:

- Positions: `/ ARENA_RADIUS` (400)
- Velocities: `/ maxPuckSpeed` (1100)

### Slot buffer and mask

The goals and controllers are a fixed buffer of 8 slots. `N` is not an input. It only describes how many slots a game fills:

- Slots `0` to `N - 1` hold the players. Slots `N` to `7` are unused.
- The alive mask is the only input that says which slots are real. An eliminated player's slot is masked to 0 as well, since their goal has become a wall.
- Masked slots (unused or eliminated) have their goal and controller numbers set to 0. A zero input adds nothing to the first layer's sum, so the network ignores those slots without having to learn it. The mask then tells the network which zeros mean "no player here" rather than a real point at the centre.

Filling masked slots with leftover values instead would make the network learn to switch inputs off using the mask. A plain MLP can only approximate that, because it adds inputs together and has no direct way to multiply one by another.

In the rotated view, the pentagon and the goal positions depend only on how many slots are filled. They never change during a match. The puck and the controller positions are the inputs that change from frame to frame.

## Neural network

One hidden layer with biases:

```
h      = tanh(W1 · input + b1)       # 70 → 16
target = tanh(W2 · h + b2)           # 16 → 2
```

- 70·16 + 16 + 16·2 + 2 = **1,170 weights**.
- Weights start uniform in `[-1/√fan_in, 1/√fan_in]`. With 70 inputs, `[-1, 1]` would saturate `tanh` at the start.
- The flappy model had no biases. Here the paddle needs a resting position that is not the board centre, so the biases stay in.

## Output

- `target · ARENA_RADIUS` gives the paddle's target `(x, y)` in the rotated view. It is rotated back to world space.
- The game already clamps the target into the movable region and moves the paddle toward it at a capped speed (`movePaddles`). The network's target can be anywhere, including past the puck, which is how the paddle drives through it.
- The speed cap is the heuristic AI's cap at `aiSkill = 1`: `0.7 · paddleMaxSpeed`. A win should come from better play, not a faster paddle.

## Episode

Physics settings are the game's `DEFAULTS`, except the player count.

1. Choose `N` uniformly from 2 to 8.
2. Knock out a random set of players. Player 0 (the bot) is always alive, and at least one adversary is too:
   - Choose the number of live adversaries `a` uniformly from 1 to `N - 1`.
   - Choose which `a` of players `1` to `N - 1` stay alive, uniformly at random. The rest are knocked out.
   - A knocked-out player is handled as in the game: their goal becomes a wall, their paddle is off the board, and their slot is masked to 0.
3. For each live controller, place its paddle at a random point inside its own movable region (uniform over the pentagon).
4. Choose the puck's owner `n` uniformly from `0` to `N - 1`. A knocked-out player's region still exists, so the puck can start there.
5. Place the puck at a random point in region `n`. Give it a random direction and a speed uniform in `[minPuckSpeed, 2 · launchSpeed]` (90 to 760).
6. Run `T = 240` steps at `dt = 1/60` (4 seconds). The bot (player 0) uses the network. Every other live player uses the existing heuristic AI (`aiTarget`, `aiSkill = 0.5`). Nobody is knocked out during an episode, because a goal ends it.

Random knockouts mean the alive mask sees every pattern of gaps a real match can produce, not just "the first `N` slots are 1". With `a = N - 1`, everyone is alive, the same as the start of a real match.

Every episode is seeded. The same seed gives the same `N`, starting positions, puck, and opponent behaviour. This needs the game's `Math.random` calls to come from a seeded generator.

## Cost

Squared distance of the puck from the bot's own goal line, so pushing the puck away is rewarded. It is written as a cost to minimise, as in the flappy model.

```
depth = dot(puck - goal.a, goal.nIn)          # distance from the bot's goal line
D     = 2 · ARENA_RADIUS · cos(π / 2N)        # distance to the opposite edge, the largest possible depth
cost per step = 1 - (depth / D)²
```

- The cost per step lies in [0, 1]. It is 1 with the puck on the bot's goal line and 0 with it at the far edge.
- Squaring makes the puck's position near the bot's goal matter little and its position far away matter a lot. The bot gains most by keeping the puck deep in the board.
- **Goal against the bot:** every remaining step (including that one) is charged 1, so conceding early never looks good.
- **Goal against anyone else:** every remaining step is charged 0. The puck is gone from the bot's half for good.
- The episode cost is the mean over the `T` steps, so it lies in [0, 1].

## Training: hill climbing

```
best = random weights
best_cost = average cost over 100 episodes        # one fixed set of 100 seeds

repeat 1000 times:
    candidate = best + sigma * randn(1170)
    cost = average cost over the same 100 episodes
    if cost <= best_cost: best = candidate
```

- 1000 iterations × 100 episodes = **100,000 episode runs**.
- `sigma = 0.02`. The 100 training seeds (0–99) are fixed for the whole run. Ties are accepted (`<=`).
- At the end, test on 1000 fresh seeds (10000–10999) never used in training.

## Simulation

Training needs the game to run without a browser, thousands of times faster than real time.

- Split `game.js` into a simulation module (setup, AI, physics, `update`) with no DOM, used by both the browser and the trainer. Training then runs on the exact physics the game uses.
- The network's forward pass is a few lines of plain JS that read the weights from a JSON file, so the trained bot can play in the browser.

## Result

Not trained yet. Baselines to measure first, on the test seeds:

| | Cost (lower is better) |
|---|---|
| Stand still (target = own position) | – |
| Heuristic AI (`aiTarget`, `aiSkill = 1`) | – |
| Random starting weights | – |
| After 1000 iterations | – |

## Why not backprop through the physics

The physics is differentiable almost everywhere. Between events, positions and velocities are smooth functions of the paddle's target. A contact is a reflection about the contact normal, which is smooth in the positions too. Written in torch, autograd would return a gradient for almost every episode. The trouble is what that gradient says:

- **A miss gives a gradient of exactly 0.** If the paddle never touches the puck, the puck's path doesn't depend on the bot at all, so no change to the weights moves the cost. Missing is the case the bot most needs to learn from, and it carries no signal. Many episodes start with the puck in another player's region, so these are common.
- **Contact switches on as a step.** `if (dist >= reach) return;` is hit-or-miss. A gradient only sees changes in an infinitely small neighbourhood. It can't see "move 2 units further left and you'd have hit it", because that is a jump, not a slope.
- **Goals are jumps too.** When the puck crosses a goal line, the remaining steps' cost jumps to 1 or 0 at once.
- **Bounces amplify.** Each wall or paddle bounce multiplies the gradient by that bounce's Jacobian. Over many bounces in 240 steps the gradient can grow huge or flip sign from tiny changes. This is a known problem in differentiable billiards-style physics.
- **Kinks.** The speed cap, the minimum and maximum puck speeds, and the clamp into the movable region are piecewise. These are minor and only add corners to the slope.

So backprop through the physics can fine-tune a bot that already hits the puck, for example by angling its hits better. It can't teach the bot to go and intercept. Softening the contact (a smooth force that starts before the puck touches) or adding a shaping cost such as paddle-to-puck distance would give misses a gradient. That would be a separate experiment.

Hill climbing only compares costs, so it works through all of these. Backprop through the network alone also works, as in the imitation and reinforcement-learning options under next steps.

## Risks

- **1,170 weights is a lot for hill climbing.** A random nudge in 1,170 directions rarely improves the cost, so progress may stall early. If it does, switch to an evolution strategy, which averages many nudges per step into one direction.
- **Knockout patterns are spread thin.** Each `N` has many possible sets of live adversaries (127 for `N = 8`), and 100 training seeds can't cover them all. If the test cost is much worse for some patterns, add seeds or refresh them every so often.
- **The cost doesn't reward aiming.** A goal against anyone scores the same, and so does trapping the puck deep without scoring. That is fine for a first model about defence.

## Possible next steps

- **Imitation first.** Record `(input → aiTarget output)` from many heuristic-AI games and fit the network to it with backprop. This works because the target is a plain number, not a physics result. Then fine-tune with hill climbing from there.
- **Self-play.** Once the network beats the heuristic AI, use copies of it as the opponents.
- **Reward goals scored.** Track which player last touched the puck, and pay a bonus when the bot's hit scores.
- **Drop the constant inputs.** If the pentagon and goal weights end up near 0, replace them with `N` alone and see if the cost holds.
