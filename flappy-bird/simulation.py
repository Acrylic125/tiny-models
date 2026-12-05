#!/usr/bin/env python3
"""Watch a trained model play flappy.py. Train one first: python train_torch.py [--hidden N]

Run: python simulation.py neuron.pt   (q = quit)
     python simulation.py neuron.pt --headless 100   (no screen: score over 100 seeded games)
"""
import argparse
import curses
import random
import time

import torch

from env import DT, observe
from flappy import AIR, BIRD_X, FPS, HEIGHT, WIDTH, Game, draw, menu
from model import load


def next_pipe(game):
    """The first pipe the bird hasn't passed yet, which is what the model was trained to aim at."""
    return next(p for p in game.pipes if not p[2])


def tick(model, game):
    """One frame: the model decides, the game steps. Returns the model's score s."""
    s = model(torch.tensor(observe(game, next_pipe(game)))).item()
    if s > 0:
        game.flap()
    game.step(DT)  # fixed step, the same one used in training
    return s


def run(stdscr, model, name, speed):
    game = Game()
    while True:
        stdscr.nodelay(True)
        game.reset()
        while game.alive:
            start = time.monotonic()
            if stdscr.getch() in (ord("q"), ord("Q")):
                return
            s = tick(model, game)
            rows = game.board()
            r, c = min(max(int(game.y), 0), HEIGHT - 1), int(BIRD_X)
            rows[r] = rows[r][:c] + AIR + rows[r][c + 1:]  # drawn separately in yellow
            draw(stdscr, rows, f"{name}  Score: {game.score}  s={s:+.2f} {'FLAP' if s > 0 else '    '}  Q: quit", (r, c))
            time.sleep(max(0, DT / speed - (time.monotonic() - start)))
        curses.flushinp()
        if not menu(stdscr, game, "GAME OVER", [f"{name} scored {game.score}"], "REPLAY"):
            return


def headless(model, games, max_frames):
    """Play seeded games without a screen. A game stops at a crash or after max_frames frames."""
    scores = []
    for seed in range(games):
        random.seed(seed)
        game = Game()
        frames = 0
        while game.alive and frames < max_frames:
            tick(model, game)
            frames += 1
        scores.append(game.score)
        print(f"game {seed:3d}  score {game.score:4d}  {'crashed' if not game.alive else 'still alive'} after {frames} frames")
    print(f"\nmean score {sum(scores) / len(scores):.1f}   min {min(scores)}   max {max(scores)}")


def main(stdscr, model, name, speed):
    curses.curs_set(0)
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(1, curses.COLOR_YELLOW, -1)

    h, w = stdscr.getmaxyx()
    if h < HEIGHT + 1 or w < WIDTH:
        return f"Terminal too small: need {WIDTH}x{HEIGHT + 1}, have {w}x{h}."
    if menu(stdscr, None, "FLAPPY BIRD", [f"{name} is flying"], "WATCH"):
        run(stdscr, model, name, speed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="a .pt file saved by train_torch.py")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
    parser.add_argument("--headless", type=int, metavar="GAMES", help="play this many seeded games without a screen")
    parser.add_argument("--max-frames", type=int, default=FPS * 60, help="headless: stop a game after this many frames")
    args = parser.parse_args()

    with torch.no_grad():
        model = load(args.model)
        if args.headless:
            headless(model, args.headless, args.max_frames)
        else:
            msg = curses.wrapper(main, model, args.model, args.speed)
            if msg:
                print(msg)
