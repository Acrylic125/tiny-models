#!/usr/bin/env python3
"""Super simple ASCII flappy bird. Run: python3 flappy.py   (space = flap, q = quit)"""
import curses
import random
import time

WIDTH, HEIGHT = 64, 48
AIR, OBSTACLE, BIRD = " ", "#", "O"

BIRD_X = WIDTH / 2  # centered horizontally
GRAVITY = 80.0  # rows / s^2
FLAP_VELOCITY = -28.0  # rows / s
SCROLL_SPEED = 20.0  # cols / s
PIPE_WIDTH = 6
PIPE_GAP = 15
PIPE_SPACING = 30
FPS = 30


class Game:
    def __init__(self):
        self.reset()

    def reset(self):
        self.y = HEIGHT / 2.0
        self.vy = 0.0
        self.score = 0
        self.alive = True
        self.pipes = []  # each: [x (float, left edge), gap_top (float), scored]
        x = float(WIDTH + 10)
        while x < WIDTH * 2:
            self._spawn(x)
            x += PIPE_SPACING

    def _spawn(self, x):
        gap_top = random.uniform(6, HEIGHT - PIPE_GAP - 6)
        self.pipes.append([x, gap_top, False])

    def flap(self):
        self.vy = FLAP_VELOCITY

    def step(self, dt):
        self.vy += GRAVITY * dt
        self.y += self.vy * dt

        for p in self.pipes:
            p[0] -= SCROLL_SPEED * dt
            if not p[2] and p[0] + PIPE_WIDTH < BIRD_X:
                p[2] = True
                self.score += 1
        self.pipes = [p for p in self.pipes if p[0] + PIPE_WIDTH > 0]
        while self.pipes[-1][0] < WIDTH:
            self._spawn(self.pipes[-1][0] + PIPE_SPACING)

        # collision is judged on the same cells that get rendered
        row, col = int(self.y), int(BIRD_X)
        if row < 0 or row >= HEIGHT or self._obstacle_at(col, row):
            self.alive = False

    def _obstacle_at(self, col, row):
        for x, gap_top, _ in self.pipes:
            if int(x) <= col < int(x) + PIPE_WIDTH and not (gap_top <= row < gap_top + PIPE_GAP):
                return True
        return False

    def board(self):
        """Return HEIGHT strings of WIDTH chars (bird row contains BIRD)."""
        rows = []
        for r in range(HEIGHT):
            rows.append("".join(OBSTACLE if self._obstacle_at(c, r) else AIR for c in range(WIDTH)))
        r = min(max(int(self.y), 0), HEIGHT - 1)
        c = int(BIRD_X)
        rows[r] = rows[r][:c] + BIRD + rows[r][c + 1:]
        return rows


def put_centered(rows, row, text):
    col = (WIDTH - len(text)) // 2
    rows[row] = rows[row][:col] + text + rows[row][col + len(text):]


def draw(stdscr, rows, status, bird_pos=None):
    for r, line in enumerate(rows):
        stdscr.addstr(r, 0, line)
    if bird_pos:
        r, c = bird_pos
        stdscr.addstr(r, c, BIRD, curses.color_pair(1) | curses.A_BOLD)
    stdscr.addstr(HEIGHT, 0, status.ljust(WIDTH)[:WIDTH])
    stdscr.refresh()


def menu(stdscr, game, title, lines, button):
    """Static screen with a button. Returns True to proceed, False to quit."""
    rows = game.board() if game else [AIR * WIDTH for _ in range(HEIGHT)]
    put_centered(rows, 16, title)
    for i, line in enumerate(lines):
        put_centered(rows, 20 + i, line)
    put_centered(rows, 26, "+" + "-" * (len(button) + 2) + "+")
    put_centered(rows, 27, "| " + button + " |")
    put_centered(rows, 28, "+" + "-" * (len(button) + 2) + "+")
    stdscr.nodelay(False)
    stdscr.erase()
    draw(stdscr, rows, "SPACE / ENTER: select    Q: quit")
    while True:
        key = stdscr.getch()
        if key in (ord(" "), ord("\n"), curses.KEY_ENTER):
            return True
        if key in (ord("q"), ord("Q")):
            return False


def play(stdscr, game):
    stdscr.nodelay(True)
    game.reset()
    game.flap()
    last = time.monotonic()
    while game.alive:
        while True:  # drain input
            key = stdscr.getch()
            if key == -1:
                break
            if key == ord(" "):
                game.flap()
            elif key in (ord("q"), ord("Q")):
                return False
        now = time.monotonic()
        game.step(min(now - last, 0.05))
        last = now
        rows = game.board()
        r = min(max(int(game.y), 0), HEIGHT - 1)
        c = int(BIRD_X)
        rows[r] = rows[r][:c] + AIR + rows[r][c + 1:]  # drawn separately in yellow
        draw(stdscr, rows, f"Score: {game.score}    SPACE: flap    Q: quit", (r, c))
        time.sleep(max(0, 1 / FPS - (time.monotonic() - now)))
    return True


def main(stdscr):
    curses.curs_set(0)
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(1, curses.COLOR_YELLOW, -1)

    h, w = stdscr.getmaxyx()
    if h < HEIGHT + 1 or w < WIDTH:
        return f"Terminal too small: need {WIDTH}x{HEIGHT + 1}, have {w}x{h}."

    game = Game()
    if not menu(stdscr, None, "FLAPPY BIRD", ["Press SPACE to flap"], "PLAY"):
        return
    while True:
        if not play(stdscr, game):
            return
        stdscr.nodelay(False)
        curses.flushinp()
        if not menu(stdscr, game, "GAME OVER", [f"Score: {game.score}"], "REPLAY"):
            return


if __name__ == "__main__":
    msg = curses.wrapper(main)
    if msg:
        print(msg)
