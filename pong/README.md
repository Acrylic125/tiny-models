# N-Player Pong (Web)

Run: open `index.html` in a browser (no build or server needed).

## Arena

- `n` players play on a regular `2n`-gon centred on the origin.
- Edges alternate **goal, wall, goal, wall, ...**. Player `i` defends goal edge `2i`.
- The puck spawns at the centre with a random direction.

## Controllers

- Player 1 (bottom) moves their paddle with the **mouse**; the other players are AI.
- Each paddle is a round mallet that moves freely (2D) inside its zone: the
  wedge from the origin to the midpoints of the two wall edges beside its goal.
  Zones tile the arena without overlapping.

## Physics

- **Paddle → puck:** the paddle's velocity is transferred to the puck on contact
  (paddle treated as infinite mass, with a bounce coefficient). The contact point
  sets the bounce angle; grip passes on some sideways paddle motion.
- **Puck → wall:** the puck ricochets, keeping only part of its normal speed
  (wall restitution < 1), so every wall hit loses speed.
- Light rolling friction, plus a minimum speed so the puck never stalls.

## Rules

- The puck fully crossing a goal edge costs that player a life.
- A player with no lives is eliminated and their goal becomes a wall.
- Last player standing wins.

## Settings (start screen)

Players, lives, puck radius / launch speed / max speed / min speed, wall and paddle
restitution, paddle grip, friction, paddle radius / max speed, AI skill, and
whether Player 1 is human. Defaults live in `DEFAULTS` in `game.js`.

## Keys

`Space` pause · `R` restart · `Esc` back to menu
