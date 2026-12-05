#!/usr/bin/env python3
"""Hill climbing on a torch policy (see INITIAL_MODEL.md). No backprop: the 0/1 flap has zero gradient.

Run with --hidden N to use one hidden layer of N tanh units instead of the single neuron."""
import argparse
import copy
import random

import torch

from env import DT, EPISODE_STEPS, observe
from flappy import HEIGHT, PIPE_GAP, Game
from model import HiddenLayer, Neuron, save

SIGMA = 0.01
ITERATIONS = 1000
TRAIN_SEEDS = list(range(20))
TEST_SEEDS = list(range(10_000, 10_100))  # never used during training


def episode(model, seed):
    """Same episode as env.episode, with the torch neuron deciding. Returns (average cost, survived)."""
    random.seed(seed)
    game = Game()
    game.y = random.uniform(0.2, 0.8) * HEIGHT
    game.vy = 0.0
    pipe = game.pipes[0]

    total = 0.0
    for t in range(EPISODE_STEPS):
        if model.flap(observe(game, pipe)):
            game.flap()
        game.step(DT)
        if not game.alive:
            total += EPISODE_STEPS - t  # crash: this and every remaining step costs the max (1)
            return total / EPISODE_STEPS, False
        total += abs(game.y - (pipe[1] + PIPE_GAP / 2)) / HEIGHT
    return total / EPISODE_STEPS, True


def evaluate(model, seeds):
    return sum(episode(model, s)[0] for s in seeds) / len(seeds)


def nudge(model, generator):
    candidate = copy.deepcopy(model)
    with torch.no_grad():
        for p in candidate.parameters():
            p.add_(SIGMA * torch.randn(p.shape, generator=generator))
    return candidate


def fmt(model):
    def rnd(w):
        return [rnd(v) for v in w] if isinstance(w, list) else round(w, 3)

    return rnd(model.weights())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden", type=int, default=0, help="hidden units (0 = single neuron)")
    parser.add_argument("--save", help="where to save the trained model (default: neuron.pt or hidden<N>.pt)")
    args = parser.parse_args()
    make = (lambda **kw: HiddenLayer(args.hidden, **kw)) if args.hidden else Neuron

    gen = torch.Generator().manual_seed(0)  # separate from the game's global random, which episodes reseed

    with torch.no_grad():
        never = make()
        for p in never.parameters():
            p.zero_()
        best = make(generator=gen)
        best_cost = evaluate(best, TRAIN_SEEDS)
        print(f"never flap (all weights 0): train cost {evaluate(never, TRAIN_SEEDS):.3f}")
        print(f"start  w={fmt(best)}  cost {best_cost:.3f}")

        for i in range(1, ITERATIONS + 1):
            candidate = nudge(best, gen)
            cost = evaluate(candidate, TRAIN_SEEDS)
            if cost <= best_cost:
                best, best_cost = candidate, cost
            if i % 50 == 0:
                print(f"iter {i:4d}  cost {best_cost:.3f}  w={fmt(best)}")

        test = [episode(best, s) for s in TEST_SEEDS]
        test_cost = sum(c for c, _ in test) / len(test)
        survived = sum(alive for _, alive in test)

    label = "(dv, dy, dx)" if not args.hidden else "[hidden (one (dv, dy, dx) row per unit), out]"
    print(f"\nfinal weights {label}: {fmt(best)}")
    print(f"train cost {best_cost:.3f}   test cost (100 fresh starts) {test_cost:.3f}")
    print(f"survived {survived}/{len(TEST_SEEDS)} test starts")

    path = args.save or (f"hidden{args.hidden}.pt" if args.hidden else "neuron.pt")
    save(best, path)
    print(f"saved model to {path}")


if __name__ == "__main__":
    main()
