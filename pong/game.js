'use strict';

// ---------- Config ----------

const DEFAULTS = {
  players: 3,
  humanPlayer: true,
  lives: 5,
  puckRadius: 14,
  launchSpeed: 380,
  minPuckSpeed: 90,
  maxPuckSpeed: 1100,
  wallRestitution: 0.85,
  paddleRestitution: 0.95,
  paddleGrip: 0.35,
  friction: 0.06,
  paddleRadius: 30,
  paddleMaxSpeed: 2200,
  aiSkill: 0.5,
  showZones: true,
};

const FIELDS = [
  { key: 'players', label: 'Players (n)', min: 2, max: 8, step: 1 },
  { key: 'lives', label: 'Lives', min: 1, max: 20, step: 1 },
  { key: 'puckRadius', label: 'Puck radius', min: 4, max: 40, step: 1 },
  { key: 'launchSpeed', label: 'Puck launch speed', min: 50, max: 1500, step: 10 },
  { key: 'minPuckSpeed', label: 'Puck min speed', min: 0, max: 500, step: 10 },
  { key: 'maxPuckSpeed', label: 'Puck max speed', min: 200, max: 3000, step: 50 },
  { key: 'wallRestitution', label: 'Wall restitution (0–1)', min: 0, max: 1, step: 0.05 },
  { key: 'paddleRestitution', label: 'Paddle restitution (0–1)', min: 0, max: 1, step: 0.05 },
  { key: 'paddleGrip', label: 'Paddle grip (0–1)', min: 0, max: 1, step: 0.05 },
  { key: 'friction', label: 'Friction (speed lost / s)', min: 0, max: 0.9, step: 0.01 },
  { key: 'paddleRadius', label: 'Paddle radius', min: 8, max: 80, step: 1 },
  { key: 'paddleMaxSpeed', label: 'Paddle max speed', min: 200, max: 5000, step: 100 },
  { key: 'aiSkill', label: 'AI skill (0–1)', min: 0, max: 1, step: 0.05 },
  { key: 'humanPlayer', label: 'Player 1 is you (mouse)', type: 'bool' },
  { key: 'showZones', label: 'Show paddle zones', type: 'bool' },
];

const ARENA_RADIUS = 400; // circumradius of the 2n-gon, world units
const SUBSTEPS = 8;
const COUNTDOWN = 1.0;
const STORAGE_KEY = 'npong.settings';

// ---------- Vector helpers ----------

const v = (x, y) => ({ x, y });
const add = (a, b) => v(a.x + b.x, a.y + b.y);
const sub = (a, b) => v(a.x - b.x, a.y - b.y);
const mul = (a, s) => v(a.x * s, a.y * s);
const dot = (a, b) => a.x * b.x + a.y * b.y;
const cross = (a, b) => a.x * b.y - a.y * b.x;
const len = (a) => Math.hypot(a.x, a.y);
const norm = (a) => { const l = len(a) || 1; return v(a.x / l, a.y / l); };
const lerp = (a, b, t) => v(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
const mid = (a, b) => lerp(a, b, 0.5);
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

// Returns `a` or `b` itself (same object) when the projection falls past an end.
function closestOnSegment(p, a, b) {
  const ab = sub(b, a);
  const t = dot(sub(p, a), ab) / (dot(ab, ab) || 1);
  if (t <= 0) return a;
  if (t >= 1) return b;
  return add(a, mul(ab, t));
}

// Convex polygon, either winding.
function insidePolygon(p, poly) {
  let sign = 0;
  for (let i = 0; i < poly.length; i++) {
    const c = cross(sub(poly[(i + 1) % poly.length], poly[i]), sub(p, poly[i]));
    if (Math.abs(c) < 1e-9) continue;
    if (sign === 0) sign = Math.sign(c);
    else if (Math.sign(c) !== sign) return false;
  }
  return true;
}

function clampToPolygon(p, poly) {
  if (insidePolygon(p, poly)) return p;
  let best = null;
  let bestD = Infinity;
  for (let i = 0; i < poly.length; i++) {
    const q = closestOnSegment(p, poly[i], poly[(i + 1) % poly.length]);
    const d = len(sub(p, q));
    if (d < bestD) { bestD = d; best = q; }
  }
  return best;
}

// ---------- Game setup ----------

function buildArena(n) {
  const N = 2 * n;
  // Rotate so player 1's goal (edge 0) sits at the bottom of the screen (+y is down).
  const theta0 = Math.PI / 2 - Math.PI / N;
  const verts = [];
  for (let k = 0; k < N; k++) {
    const th = theta0 + (2 * Math.PI * k) / N;
    verts.push(v(ARENA_RADIUS * Math.cos(th), ARENA_RADIUS * Math.sin(th)));
  }
  const edges = [];
  for (let k = 0; k < N; k++) {
    const a = verts[k];
    const b = verts[(k + 1) % N];
    const m = mid(a, b);
    edges.push({ a, b, mid: m, nIn: norm(mul(m, -1)), goalOf: k % 2 === 0 ? k / 2 : -1 });
  }
  return { N, verts, edges, side: len(sub(edges[0].b, edges[0].a)) };
}

function playerColor(i, n) {
  return `hsl(${(i * 360) / n + 10}, 85%, 62%)`;
}

function newGame(cfg) {
  const n = cfg.players;
  const arena = buildArena(n);
  const { N, edges } = arena;
  const origin = v(0, 0);

  const players = [];
  for (let i = 0; i < n; i++) {
    const goal = edges[2 * i];
    const prevWall = edges[(2 * i - 1 + N) % N];
    const nextWall = edges[(2 * i + 1) % N];
    const zone = [origin, prevWall.mid, goal.a, goal.b, nextWall.mid];
    const start = add(goal.mid, mul(goal.nIn, 60));
    players.push({
      idx: i,
      human: cfg.humanPlayer && i === 0,
      color: playerColor(i, n),
      lives: cfg.lives,
      alive: true,
      goal,
      zone,
      tangent: norm(sub(goal.b, goal.a)),
      pos: start,
      prevPos: start,
      vel: v(0, 0),
      target: start,
      aiTimer: 0,
      aim: null,
      aimError: 0,
      aimErrorTimer: 0,
      flash: 0,
    });
  }

  return {
    cfg,
    arena,
    players,
    puck: { pos: v(0, 0), vel: v(0, 0), trail: [] },
    phase: 'countdown',
    timer: COUNTDOWN,
    paused: false,
    winner: null,
  };
}

function launchPuck(game) {
  const alive = game.players.filter((p) => p.alive);
  const aimAt = alive[Math.floor(Math.random() * alive.length)].goal.mid;
  const angle = Math.atan2(aimAt.y, aimAt.x) + (Math.random() - 0.5) * 0.9;
  game.puck.pos = v(0, 0);
  game.puck.vel = v(Math.cos(angle) * game.cfg.launchSpeed, Math.sin(angle) * game.cfg.launchSpeed);
  game.puck.trail = [];
}

// ---------- AI ----------

function aiTarget(game, p) {
  const { cfg, puck } = game;
  const { goal, tangent } = p;
  const nIn = goal.nIn;
  const r = cfg.puckRadius + cfg.paddleRadius;
  const guard = 35 + 25 * cfg.aiSkill;
  const puckDepth = dot(sub(puck.pos, goal.a), nIn);
  const paddleDepth = dot(sub(p.pos, goal.a), nIn);
  const towardGoal = -dot(puck.vel, nIn);
  const lateralOf = (q) => dot(sub(q, goal.mid), tangent);
  const onGuardLine = (lat) => add(add(goal.mid, mul(tangent, lat)), mul(nIn, guard));
  const noise = p.aimError;

  // Strike: puck in the goal-side half of my zone and I'm between it and my goal ->
  // drive it at an opponent's goal.
  const strikeDepth = len(goal.mid) * 0.5;
  if (insidePolygon(puck.pos, p.zone) && puckDepth < strikeDepth) {
    if (!p.aim) {
      const rivals = game.players.filter((q) => q.alive && q !== p);
      const rival = rivals[Math.floor(Math.random() * rivals.length)];
      const miss = (Math.random() - 0.5) * (1.6 - cfg.aiSkill);
      p.aim = lerp(rival.goal.a, rival.goal.b, 0.5 + miss);
      // Bank shot: aim at the target's mirror image across a wall beside that goal.
      if (Math.random() < 0.6 * cfg.aiSkill) {
        const { N, edges } = game.arena;
        const k = 2 * rival.idx + (Math.random() < 0.5 ? 1 : -1);
        const wall = edges[(k + N) % N];
        p.aim = sub(p.aim, mul(wall.nIn, 2 * dot(sub(p.aim, wall.a), wall.nIn)));
      }
    }
    if (paddleDepth < puckDepth - r * 0.5) {
      let shot = norm(sub(p.aim, puck.pos));
      if (dot(shot, nIn) < 0.3) shot = norm(add(shot, nIn));
      // Line up behind the puck along `shot`, then drive through it.
      const lined = dot(norm(sub(puck.pos, p.pos)), shot) > 0.85;
      return lined ? add(puck.pos, mul(shot, 40)) : sub(puck.pos, mul(shot, r));
    }
  } else {
    p.aim = null;
  }
  // Defend: predict where the puck crosses the guard line (ignoring bounces).
  if (towardGoal > 1) {
    const t = Math.max(0, (puckDepth - guard) / towardGoal);
    const predicted = add(puck.pos, mul(puck.vel, t));
    return onGuardLine(lateralOf(predicted) + noise);
  }
  // Idle: shadow the puck near the goal.
  return onGuardLine(lateralOf(puck.pos) * 0.6 + noise);
}

// ---------- Physics ----------

function movePaddles(game, dt, mouseWorld) {
  const { cfg } = game;
  for (const p of game.players) {
    p.prevPos = p.pos;
    if (!p.alive) { p.vel = v(0, 0); continue; }
    let maxSpeed = cfg.paddleMaxSpeed;
    if (p.human) {
      if (mouseWorld) p.target = mouseWorld;
    } else {
      maxSpeed *= 0.15 + 0.55 * cfg.aiSkill;
      p.aiTimer -= dt;
      p.aimErrorTimer -= dt;
      if (p.aimErrorTimer <= 0) {
        // Held for a while so the error doesn't average out between re-targets.
        p.aimError = (Math.random() - 0.5) * (1 - cfg.aiSkill) * game.arena.side * 1.2;
        p.aimErrorTimer = 0.4 + Math.random() * 0.6;
      }
      if (p.aiTimer <= 0) {
        p.target = aiTarget(game, p);
        p.aiTimer = 0.02 + (1 - cfg.aiSkill) * 0.2;
      }
    }
    const desired = clampToPolygon(p.target, p.zone);
    const delta = sub(desired, p.pos);
    const step = Math.min(len(delta), maxSpeed * dt);
    p.pos = add(p.pos, mul(norm(delta), step));
    p.vel = dt > 0 ? mul(sub(p.pos, p.prevPos), 1 / dt) : v(0, 0);
  }
}

function collidePaddle(game, p, center) {
  const { cfg, puck } = game;
  const reach = cfg.puckRadius + cfg.paddleRadius;
  const d = sub(puck.pos, center);
  const dist = len(d);
  if (dist >= reach) return;
  const n = dist > 1e-6 ? mul(d, 1 / dist) : p.goal.nIn;
  puck.pos = add(center, mul(n, reach));
  // Paddle has infinite mass: reflect the puck's velocity relative to the paddle,
  // and let grip drag the puck's sideways speed toward the paddle's.
  const rel = sub(puck.vel, p.vel);
  const vn = dot(rel, n);
  if (vn >= 0) return;
  const tangential = sub(rel, mul(n, vn));
  puck.vel = sub(puck.vel, add(mul(n, (1 + cfg.paddleRestitution) * vn), mul(tangential, cfg.paddleGrip)));
}

function collideWalls(game) {
  const { cfg, puck, arena, players } = game;
  for (const e of arena.edges) {
    const isOpenGoal = e.goalOf >= 0 && players[e.goalOf].alive;
    if (isOpenGoal) continue;
    const q = closestOnSegment(puck.pos, e.a, e.b);
    const d = sub(puck.pos, q);
    const dist = len(d);
    const behind = dot(d, e.nIn) < 0 && q !== e.a && q !== e.b;
    if (dist >= cfg.puckRadius && !behind) continue;
    // Pushed through the wall (e.g. squeezed by a paddle): put it back inside.
    const n = dist > 1e-6 && !behind && dot(d, e.nIn) > 0 ? mul(d, 1 / dist) : e.nIn;
    puck.pos = add(q, mul(n, cfg.puckRadius));
    const vn = dot(puck.vel, n);
    // Ricochet, losing part of the normal speed to the wall.
    if (vn < 0) puck.vel = sub(puck.vel, mul(n, (1 + cfg.wallRestitution) * vn));
  }
}

function checkGoal(game) {
  const { cfg, puck } = game;
  for (const p of game.players) {
    if (!p.alive) continue;
    if (dot(sub(puck.pos, p.goal.a), p.goal.nIn) < -cfg.puckRadius) return p;
  }
  return null;
}

function clampPuckSpeed(game) {
  const { cfg, puck } = game;
  const s = len(puck.vel);
  if (s > cfg.maxPuckSpeed) puck.vel = mul(puck.vel, cfg.maxPuckSpeed / s);
  else if (s < cfg.minPuckSpeed) {
    puck.vel = s > 1e-6 ? mul(puck.vel, cfg.minPuckSpeed / s) : mul(norm(mul(puck.pos, -1)), cfg.minPuckSpeed);
  }
}

function concede(game, p) {
  p.lives -= 1;
  p.flash = 1;
  if (p.lives <= 0) p.alive = false;
  const alive = game.players.filter((q) => q.alive);
  if (alive.length <= 1) {
    game.phase = 'over';
    game.winner = alive[0] || null;
    showBanner(game);
    return;
  }
  game.phase = 'countdown';
  game.timer = COUNTDOWN;
  game.puck.pos = v(0, 0);
  game.puck.vel = v(0, 0);
  game.puck.trail = [];
}

function update(game, dt, mouseWorld) {
  for (const p of game.players) p.flash = Math.max(0, p.flash - dt * 1.5);
  if (game.paused || game.phase === 'over') return;

  movePaddles(game, dt, mouseWorld);

  if (game.phase === 'countdown') {
    game.timer -= dt;
    if (game.timer <= 0) { launchPuck(game); game.phase = 'play'; }
    return;
  }

  const { puck, cfg } = game;
  const h = dt / SUBSTEPS;
  const drag = Math.pow(1 - cfg.friction, h);
  for (let s = 1; s <= SUBSTEPS; s++) {
    puck.pos = add(puck.pos, mul(puck.vel, h));
    puck.vel = mul(puck.vel, drag);
    for (const p of game.players) {
      if (p.alive) collidePaddle(game, p, lerp(p.prevPos, p.pos, s / SUBSTEPS));
    }
    collideWalls(game);
    clampPuckSpeed(game);
    const scoredOn = checkGoal(game);
    if (scoredOn) { concede(game, scoredOn); return; }
  }
  puck.trail.push(puck.pos);
  if (puck.trail.length > 14) puck.trail.shift();
}

// ---------- Rendering ----------

const canvas = document.getElementById('arena');
const ctx = canvas.getContext('2d');
let view = { scale: 1, cx: 0, cy: 0 };

function resize() {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(window.innerWidth * dpr);
  canvas.height = Math.round(window.innerHeight * dpr);
  const size = Math.min(window.innerWidth, window.innerHeight);
  view = {
    scale: (size / (2 * ARENA_RADIUS + 120)) * dpr,
    cx: canvas.width / 2,
    cy: canvas.height / 2 + 10 * dpr,
  };
}

function toWorld(clientX, clientY) {
  const dpr = window.devicePixelRatio || 1;
  return v((clientX * dpr - view.cx) / view.scale, (clientY * dpr - view.cy) / view.scale);
}

function line(a, b) {
  ctx.beginPath();
  ctx.moveTo(a.x, a.y);
  ctx.lineTo(b.x, b.y);
  ctx.stroke();
}

function render(game, mouseWorld) {
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#121212';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (!game) return;

  const { cfg, arena, players, puck } = game;
  const px = (window.devicePixelRatio || 1) / view.scale; // one CSS pixel in world units
  ctx.setTransform(view.scale, 0, 0, view.scale, view.cx, view.cy);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Zones
  if (cfg.showZones) {
    for (const p of players) {
      if (!p.alive) continue;
      ctx.beginPath();
      p.zone.forEach((q, i) => (i ? ctx.lineTo(q.x, q.y) : ctx.moveTo(q.x, q.y)));
      ctx.closePath();
      ctx.fillStyle = p.color.replace('62%)', '62%, 0.09)').replace('hsl', 'hsla');
      ctx.fill();
    }
    ctx.strokeStyle = '#8a8a8a';
    ctx.lineWidth = 2 * px;
    ctx.setLineDash([8 * px, 6 * px]);
    for (let k = 1; k < arena.N; k += 2) line(v(0, 0), arena.edges[k].mid);
    ctx.setLineDash([]);
  }

  // Centre circle
  ctx.strokeStyle = '#d8d8d8';
  ctx.lineWidth = 2 * px;
  ctx.beginPath();
  ctx.arc(0, 0, 55, 0, Math.PI * 2);
  ctx.stroke();

  // Edges
  for (const e of arena.edges) {
    const owner = e.goalOf >= 0 ? players[e.goalOf] : null;
    if (owner && owner.alive) {
      ctx.strokeStyle = owner.color;
      ctx.lineWidth = (3 + owner.flash * 8) * px;
      ctx.setLineDash([10 * px, 8 * px]);
    } else {
      ctx.strokeStyle = owner ? '#5a5a5a' : '#d8d8d8';
      ctx.lineWidth = 2.5 * px;
      ctx.setLineDash([]);
    }
    line(e.a, e.b);
  }
  ctx.setLineDash([]);

  // Labels + lives, outside each goal
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  for (const p of players) {
    const out = mul(p.goal.nIn, -1);
    const labelPos = add(p.goal.mid, mul(out, 26));
    ctx.fillStyle = p.alive ? p.color : '#555';
    ctx.font = `600 ${15}px ui-sans-serif, system-ui, sans-serif`;
    const name = `P${p.idx + 1}${p.human ? ' (you)' : ''}`;
    ctx.fillText(p.alive ? name : `${name} out`, labelPos.x, labelPos.y);
    const dotsPos = add(p.goal.mid, mul(out, 46));
    const gap = 12;
    for (let k = 0; k < cfg.lives; k++) {
      const c = add(dotsPos, mul(p.tangent, (k - (cfg.lives - 1) / 2) * gap));
      ctx.beginPath();
      ctx.arc(c.x, c.y, 3.5, 0, Math.PI * 2);
      if (k < p.lives) ctx.fill();
      else { ctx.strokeStyle = '#444'; ctx.lineWidth = 1.2 * px; ctx.stroke(); }
    }
  }

  // Paddles
  for (const p of players) {
    if (!p.alive) continue;
    ctx.fillStyle = p.color;
    ctx.beginPath();
    ctx.arc(p.pos.x, p.pos.y, cfg.paddleRadius, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = 'rgba(18,18,18,0.45)';
    ctx.lineWidth = 2 * px;
    ctx.beginPath();
    ctx.arc(p.pos.x, p.pos.y, cfg.paddleRadius * 0.55, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Puck + trail
  if (game.phase === 'play') {
    puck.trail.forEach((q, i) => {
      ctx.fillStyle = `rgba(230,230,230,${(i / puck.trail.length) * 0.18})`;
      ctx.beginPath();
      ctx.arc(q.x, q.y, cfg.puckRadius * (0.4 + (0.6 * i) / puck.trail.length), 0, Math.PI * 2);
      ctx.fill();
    });
  }
  if (game.phase !== 'over') {
    ctx.fillStyle = '#f2f2f2';
    ctx.beginPath();
    ctx.arc(puck.pos.x, puck.pos.y, cfg.puckRadius, 0, Math.PI * 2);
    ctx.fill();
  }

  // Countdown
  if (game.phase === 'countdown') {
    ctx.fillStyle = 'rgba(230,230,230,0.5)';
    ctx.font = `600 ${28}px ui-sans-serif, system-ui, sans-serif`;
    ctx.fillText('Ready', 0, -85);
  }

  // Mouse crosshair
  const human = players.find((p) => p.human);
  if (mouseWorld && human && game.phase !== 'over') {
    ctx.strokeStyle = 'rgba(230,230,230,0.6)';
    ctx.lineWidth = 1.5 * px;
    ctx.beginPath();
    ctx.arc(mouseWorld.x, mouseWorld.y, 5, 0, Math.PI * 2);
    ctx.stroke();
  }

  if (game.paused) {
    ctx.fillStyle = 'rgba(230,230,230,0.8)';
    ctx.font = `600 ${32}px ui-sans-serif, system-ui, sans-serif`;
    ctx.fillText('Paused', 0, 0);
  }
}

// ---------- UI ----------

const els = {
  menu: document.getElementById('menu'),
  form: document.getElementById('settings'),
  fields: document.getElementById('fields'),
  hud: document.getElementById('hud'),
  hudText: document.getElementById('hud-text'),
  banner: document.getElementById('banner'),
  bannerTitle: document.getElementById('banner-title'),
  bannerSub: document.getElementById('banner-sub'),
};

function loadSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}');
    return { ...DEFAULTS, ...saved };
  } catch {
    return { ...DEFAULTS };
  }
}

function saveSettings(cfg) {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(cfg)); } catch { /* storage unavailable */ }
}

function renderFields(cfg) {
  els.fields.innerHTML = '';
  for (const f of FIELDS) {
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.name = f.key;
    if (f.type === 'bool') {
      label.className = 'field check';
      input.type = 'checkbox';
      input.checked = !!cfg[f.key];
      label.append(input, Object.assign(document.createElement('span'), { textContent: f.label }));
    } else {
      label.className = 'field';
      Object.assign(input, { type: 'number', min: f.min, max: f.max, step: f.step, value: cfg[f.key] });
      label.append(Object.assign(document.createElement('span'), { textContent: f.label }), input);
    }
    els.fields.append(label);
  }
}

function readFields() {
  const cfg = { ...DEFAULTS };
  for (const f of FIELDS) {
    const input = els.form.elements[f.key];
    if (f.type === 'bool') { cfg[f.key] = input.checked; continue; }
    const x = parseFloat(input.value);
    cfg[f.key] = Number.isFinite(x) ? clamp(x, f.min, f.max) : DEFAULTS[f.key];
    if (f.step === 1) cfg[f.key] = Math.round(cfg[f.key]);
  }
  if (cfg.minPuckSpeed > cfg.maxPuckSpeed) cfg.minPuckSpeed = cfg.maxPuckSpeed;
  return cfg;
}

function updateHud(game) {
  if (!game) return;
  const alive = game.players.filter((p) => p.alive).length;
  els.hudText.textContent = `${game.players.length} players · ${alive} alive`;
}

function showBanner(game) {
  const w = game.winner;
  els.bannerTitle.textContent = w ? (w.human ? 'You win!' : `P${w.idx + 1} wins`) : 'Draw';
  els.bannerSub.textContent = w ? `${w.lives} ${w.lives === 1 ? 'life' : 'lives'} left` : '';
  els.banner.classList.remove('hidden');
  canvas.classList.remove('playing');
}

let game = null;
let mouseWorld = null;

function start(cfg) {
  game = newGame(cfg);
  els.menu.classList.add('hidden');
  els.banner.classList.add('hidden');
  els.hud.classList.remove('hidden');
  canvas.classList.toggle('playing', cfg.humanPlayer);
}

function openMenu() {
  game = null;
  els.banner.classList.add('hidden');
  els.hud.classList.add('hidden');
  els.menu.classList.remove('hidden');
  canvas.classList.remove('playing');
}

els.form.addEventListener('submit', (e) => {
  e.preventDefault();
  const cfg = readFields();
  saveSettings(cfg);
  start(cfg);
});
document.getElementById('reset-defaults').addEventListener('click', () => renderFields(DEFAULTS));
document.getElementById('play-again').addEventListener('click', () => game && start(game.cfg));
document.getElementById('to-menu').addEventListener('click', openMenu);

window.addEventListener('mousemove', (e) => { mouseWorld = toWorld(e.clientX, e.clientY); });
window.addEventListener('keydown', (e) => {
  if (!game || !els.menu.classList.contains('hidden')) return;
  if (e.code === 'Space' && game.phase !== 'over') { e.preventDefault(); game.paused = !game.paused; }
  else if (e.code === 'KeyR') start(game.cfg);
  else if (e.code === 'Escape') openMenu();
});
window.addEventListener('resize', resize);

let last = performance.now();
function frame(now) {
  const dt = Math.min((now - last) / 1000, 1 / 30);
  last = now;
  if (game) {
    update(game, dt, mouseWorld);
    updateHud(game);
  }
  render(game, mouseWorld);
  requestAnimationFrame(frame);
}

resize();
renderFields(loadSettings());
requestAnimationFrame(frame);
