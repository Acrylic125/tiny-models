"""Headless episodes on top of flappy.Game: one neuron's weights in, average cost out."""
import math
import random

from flappy import BIRD_X, FPS, HEIGHT, PIPE_GAP, PIPE_WIDTH, SCROLL_SPEED, WIDTH, Game

DT = 1.0 / FPS
# steps until the first pipe is fully behind the bird (73 with the current constants)
EPISODE_STEPS = int((WIDTH + 10 + PIPE_WIDTH - BIRD_X) / SCROLL_SPEED * FPS) + 1
DV_SCALE = 30.0  # roughly the flap speed, so dv lands near [-1, 1]


def observe(game, pipe):
    """(dv, dy, dx), each scaled to roughly [-1, 1]. dy > 0 means the bird is below the gap center."""
    gap_center = pipe[1] + PIPE_GAP / 2
    pipe_center = pipe[0] + PIPE_WIDTH / 2
    return (
        game.vy / DV_SCALE,
        (game.y - gap_center) / (HEIGHT / 2),
        (pipe_center - BIRD_X) / WIDTH,
    )


def episode(weights, seed):
    """Average per-step cost in [0, 1] (lower is better). The seed fixes the start and gap."""
    random.seed(seed)
    game = Game()
    game.y = random.uniform(0.2, 0.8) * HEIGHT
    game.vy = 0.0
    pipe = game.pipes[0]

    total = 0.0
    for t in range(EPISODE_STEPS):
        s = sum(w * x for w, x in zip(weights, observe(game, pipe)))
        if s > 0:
            game.flap()
        game.step(DT)
        if not game.alive:
            total += EPISODE_STEPS - t  # crash: this and every remaining step costs the max (1)
            break
        total += abs(game.y - (pipe[1] + PIPE_GAP / 2)) / HEIGHT
    return total / EPISODE_STEPS


def evaluate(weights, seeds):
    return sum(episode(weights, s) for s in seeds) / len(seeds)
