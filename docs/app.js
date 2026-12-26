"use strict";

const MODELS = ["fly_wired", "random_sparse", "dense"];
const MODEL_COLORS = {
  fly_wired: "#249bf0",
  random_sparse: "#ee8b2f",
  dense: "#3fb97d",
};
const ACTION_NAMES = ["CRUISE", "LEFT", "RIGHT", "JUMP"];
const ACTION_COLORS = ["#7da5c8", "#38bdf8", "#fbbf24", "#f43f5e"];
const SCENARIOS = {
  normal: { speed: 0.018, count: 1, label: "Normal" },
  fast: { speed: 0.03, count: 1, label: "Fast OOD" },
  multi: { speed: 0.018, count: 2, label: "Multi OOD" },
};

const BRAIN_GROUPS = [
  { key: "LPLC2_L", label: "LPLC2 L", color: [34, 211, 238], scale: 0.35, driveIdx: 0 },
  { key: "LPLC2_R", label: "LPLC2 R", color: [34, 211, 238], scale: 0.35, driveIdx: 1 },
  { key: "LC4_L", label: "LC4 L", color: [74, 222, 128], scale: 0.35, driveIdx: 2 },
  { key: "LC4_R", label: "LC4 R", color: [74, 222, 128], scale: 0.35, driveIdx: 3 },
  { key: "interneurons", label: "Inter.", color: [251, 191, 36], scale: 0.045, driveIdx: -1 },
  { key: "dn_all", label: "DNp01+", color: [244, 63, 94], scale: 0.035, driveIdx: -1 },
];

// Deterministic PRNG (Mulberry32) so all 3 arenas share identical swatter spawns.
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng) {
  const u = Math.max(1e-12, rng());
  const v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function softmax(logits) {
  let maxL = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > maxL) maxL = logits[i];
  const exps = new Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    exps[i] = Math.exp(logits[i] - maxL);
    sum += exps[i];
  }
  return exps.map((e) => e / sum);
}

function argmax(arr) {
  let best = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[best]) best = i;
  return best;
}

// Exact port of FlyWiredPolicy / RandomSparsePolicy forward pass (stateless h0=0).
function forwardSparse(m, obs) {
  const n = m.n_neurons;
  const win = new Float64Array(n);
  const inNodes = m.input_nodes;
  const wInRows = m.w_in_rows;
  for (let r = 0; r < inNodes.length; r++) {
    const row = wInRows[r];
    let s = 0;
    for (let j = 0; j < obs.length; j++) s += row[j] * obs[j];
    win[inNodes[r]] = s;
  }

  const h = new Float64Array(n);
  const next = new Float64Array(n);
  const rec = new Float64Array(n);
  const eT = m.edge_target;
  const eS = m.edge_source;
  const eW = m.edge_weight;
  const bias = m.bias;

  for (let t = 0; t < m.ticks; t++) {
    rec.fill(0);
    for (let e = 0; e < eW.length; e++) {
      rec[eT[e]] += eW[e] * h[eS[e]];
    }
    for (let i = 0; i < n; i++) {
      next[i] = 0.75 * h[i] + 0.25 * Math.tanh(rec[i] + win[i] + bias[i]);
    }
    h.set(next);
  }

  const logits = new Array(m.action_dim);
  for (let a = 0; a < m.action_dim; a++) {
    const row = m.actor_w[a];
    let s = m.actor_b[a];
    for (let i = 0; i < n; i++) s += row[i] * h[i];
    logits[a] = s;
  }
  return { logits, probs: softmax(logits), hidden: h };
}

// Exact port of DenseMLPPolicy forward pass.
function forwardDense(m, obs) {
  const w = m.width;
  const h1 = new Float64Array(w);
  for (let i = 0; i < w; i++) {
    const row = m.fc1_w[i];
    let s = m.fc1_b[i];
    for (let j = 0; j < obs.length; j++) s += row[j] * obs[j];
    h1[i] = Math.tanh(s);
  }
  const h2 = new Float64Array(w);
  for (let i = 0; i < w; i++) {
    const row = m.fc2_w[i];
    let s = m.fc2_b[i];
    for (let j = 0; j < w; j++) s += row[j] * h1[j];
    h2[i] = Math.tanh(s);
  }
  const logits = new Array(m.action_dim);
  for (let a = 0; a < m.action_dim; a++) {
    const row = m.actor_w[a];
    let s = m.actor_b[a];
    for (let i = 0; i < w; i++) s += row[i] * h2[i];
    logits[a] = s;
  }
  return { logits, probs: softmax(logits), hidden: h2 };
}

function forwardPolicy(model, obs) {
  return model.type === "dense_mlp" ? forwardDense(model, obs) : forwardSparse(model, obs);
}

// Exact port of FlySwatterEnv physics & looming angular optics.
class FlySwatterEnvJS {
  constructor(opts = {}) {
    this.maxSteps = opts.maxSteps ?? 500;
    this.swatterSpeed = opts.swatterSpeed ?? 0.018;
    this.swatterCount = opts.swatterCount ?? 1;
    this.enableSugar = Boolean(opts.enableSugar);
    this.strikeRadius = opts.strikeRadius ?? 0.065;
    this.spawnInterval = opts.spawnInterval ?? 70;
    this.jumpCooldownMax = 25;
    this.reset(11);
  }

  _newSwatter() {
    const side = Math.floor(this.rng() * 4);
    let ox = this.rng();
    let oy = this.rng();
    if (side === 0) ox = -0.08;
    else if (side === 1) ox = 1.08;
    else if (side === 2) oy = -0.08;
    else oy = 1.08;

    const leadSteps = 2 + this.rng() * 3;
    let lx = this.flyX + leadSteps * Math.cos(this.heading) * 0.018;
    let ly = this.flyY + leadSteps * Math.sin(this.heading) * 0.018;
    if (this.rng() < 0.25) {
      lx += randn(this.rng) * 0.12;
      ly += randn(this.rng) * 0.12;
    }
    const vx = lx - ox;
    const vy = ly - oy;
    const norm = Math.hypot(vx, vy) + 1e-9;
    const speed = Math.min(this.swatterSpeed, 0.12);
    return {
      x: ox,
      y: oy,
      vx: (vx / norm) * speed,
      vy: (vy / norm) * speed,
      radius: 0.025,
      active: true,
      near: false,
      counted: false,
      jumpEvasive: false,
      lastDistance: Math.hypot(ox - this.flyX, oy - this.flyY),
      custom: false,
    };
  }

  spawnAimedSwatter(originX, originY) {
    const ox = Math.max(-0.08, Math.min(1.08, originX));
    const oy = Math.max(-0.08, Math.min(1.08, originY));
    const dx = this.flyX - ox;
    const dy = this.flyY - oy;
    const norm = Math.hypot(dx, dy) + 1e-9;
    const speed = Math.min(this.swatterSpeed * 1.15, 0.12);
    this.swatters.push({
      x: ox,
      y: oy,
      vx: (dx / norm) * speed,
      vy: (dy / norm) * speed,
      radius: 0.028,
      active: true,
      near: false,
      counted: false,
      jumpEvasive: false,
      lastDistance: Math.hypot(ox - this.flyX, oy - this.flyY),
      custom: true,
    });
  }

  observe() {
    const th = [0, 0];
    const rate = [0, 0];
    for (const s of this.swatters) {
      if (!s.active) continue;
      const rx = s.x - this.flyX;
      const ry = s.y - this.flyY;
      const d = Math.max(Math.hypot(rx, ry), 0.015);
      const eye = rx < 0 ? 0 : 1;
      const r = s.radius;
      th[eye] = Math.max(th[eye], Math.min((2 * Math.atan(r / d)) / (Math.PI / 2), 1));
      const approaching = Math.max(0, -(rx * s.vx + ry * s.vy) / d);
      rate[eye] = Math.max(rate[eye], Math.min((approaching * 2 * r) / (d * d + r * r) / 0.02, 1));
    }
    const wallL = 1 - Math.min(this.flyX / 0.5, 1);
    const wallR = 1 - Math.min((1 - this.flyX) / 0.5, 1);
    const sugar =
      this.sugar === null
        ? 0
        : Math.max(0, 1 - Math.hypot(this.sugar.x - this.flyX, this.sugar.y - this.flyY) / 0.5);
    return [th[0], th[1], rate[0], rate[1], wallL, wallR, this.cooldown / this.jumpCooldownMax, sugar];
  }

  reset(seed) {
    this.rng = mulberry32(seed);
    this.flyX = 0.5;
    this.flyY = 0.5;
    this.heading = 0;
    this.stepCount = 0;
    this.cooldown = 0;
    this.dodges = 0;
    this.encounters = 0;
    this.jumps = 0;
    this.sugarCollected = 0;
    this.squashed = false;
    this.totalReturn = 0;
    this.swatters = [];
    this.sugar = this.enableSugar
      ? { x: 0.15 + this.rng() * 0.7, y: 0.15 + this.rng() * 0.7 }
      : null;
    for (let i = 0; i < this.swatterCount; i++) {
      this.swatters.push(this._newSwatter());
    }
    return this.observe();
  }

  step(action) {
    this.stepCount += 1;
    let rew = 0.002;
    this.cooldown = Math.max(0, this.cooldown - 1);
    const curObs = this.observe();
    const threat = Math.max(curObs[2], curObs[3]);

    if (action === 1) {
      this.heading -= 0.28;
    } else if (action === 2) {
      this.heading += 0.28;
    } else if (action === 3 && this.cooldown === 0) {
      this.cooldown = this.jumpCooldownMax;
      this.jumps += 1;
      let threatener = null;
      let bestDist = Infinity;
      for (const s of this.swatters) {
        if (!s.active) continue;
        const dist = Math.hypot(s.x - this.flyX, s.y - this.flyY);
        if (dist < bestDist) {
          bestDist = dist;
          threatener = s;
        }
      }
      let dirX = -Math.sin(this.heading);
      let dirY = Math.cos(this.heading);
      if (threatener !== null) {
        const px = -threatener.vy;
        const py = threatener.vx;
        const pn = Math.hypot(px, py) + 1e-9;
        dirX = px / pn;
        dirY = py / pn;
        const ax = this.flyX - threatener.x;
        const ay = this.flyY - threatener.y;
        const an = Math.hypot(ax, ay) + 1e-9;
        if (dirX * (ax / an) + dirY * (ay / an) < 0) {
          dirX = -dirX;
          dirY = -dirY;
        }
      }
      this.flyX += dirX * 0.18;
      this.flyY += dirY * 0.18;
      rew += threat > 0.08 ? 0.02 : -0.005;
      if (threat > 0.08) {
        for (const s of this.swatters) {
          if (s.active && Math.hypot(s.x - this.flyX, s.y - this.flyY) < 0.3) {
            s.jumpEvasive = true;
          }
        }
      }
    } else if (action === 3 && threat <= 0.08) {
      rew -= 0.005;
    }

    this.flyX += Math.cos(this.heading) * 0.022;
    this.flyY += Math.sin(this.heading) * 0.022;
    if (this.flyX < 0.03 || this.flyX > 0.97) this.heading = Math.PI - this.heading;
    if (this.flyY < 0.03 || this.flyY > 0.97) this.heading = -this.heading;
    this.flyX = Math.max(0.03, Math.min(0.97, this.flyX));
    this.flyY = Math.max(0.03, Math.min(0.97, this.flyY));

    if (this.stepCount % this.spawnInterval === 0) {
      for (let i = 0; i < this.swatterCount; i++) {
        this.swatters.push(this._newSwatter());
      }
    }

    for (const s of this.swatters) {
      if (!s.active) continue;
      const ox = s.x;
      const oy = s.y;
      s.x += s.vx;
      s.y += s.vy;
      s.radius += 0.0004;
      const sx = s.x - ox;
      const sy = s.y - oy;
      const ss = sx * sx + sy * sy + 1e-12;
      const u = Math.max(0, Math.min(1, ((this.flyX - ox) * sx + (this.flyY - oy) * sy) / ss));
      const d = Math.hypot(ox + u * sx - this.flyX, oy + u * sy - this.flyY);
      if (d < this.strikeRadius + s.radius) {
        s.active = false;
        if (!s.counted) {
          this.encounters += 1;
          s.counted = true;
        }
        this.squashed = true;
        rew -= 1.0;
      } else {
        if (d < 0.22 && !s.counted) {
          s.near = true;
          s.counted = true;
          this.encounters += 1;
        }
        if (s.near && d > s.lastDistance && d > this.strikeRadius + s.radius + 0.02) {
          s.active = false;
          this.dodges += 1;
          rew += s.jumpEvasive ? 1.0 : 0.4;
        }
        s.lastDistance = d;
        if (s.x < -0.15 || s.x > 1.15 || s.y < -0.15 || s.y > 1.15) s.active = false;
      }
    }

    if (
      this.enableSugar &&
      this.sugar !== null &&
      Math.hypot(this.sugar.x - this.flyX, this.sugar.y - this.flyY) < 0.07
    ) {
      rew += 0.1;
      this.sugarCollected += 1;
      this.sugar = { x: 0.15 + this.rng() * 0.7, y: 0.15 + this.rng() * 0.7 };
    }

    this.totalReturn += rew;
    const done = this.squashed || this.stepCount >= this.maxSteps;
    return { obs: this.observe(), done, squashed: this.squashed };
  }
}

function sampleIndices(arr, count) {
  if (arr.length <= count) return arr.slice();
  const out = [];
  for (let i = 0; i < count; i++) {
    out.push(arr[Math.round((i * (arr.length - 1)) / (count - 1))]);
  }
  return out;
}

const state = {
  weights: null,
  results: null,
  seed: "11",
  scenario: "normal",
  paused: false,
  slow: false,
  blind: false,
  sugar: false,
  episodeCounter: 0,
  frame: 0,
  envs: {},
  obs: {},
  done: {},
  lastAction: {},
  lastProbs: {},
  lastJump: {},
  squashFrame: {},
  lastHidden: null,
  brainPeaks: new Array(BRAIN_GROUPS.length).fill(0),
  brainSamples: {},
  ripples: [],
  tickAccum: 0,
  lastTs: 0,
  ready: false,
};

function setupProbRows() {
  for (const name of ["random_sparse", "dense"]) {
    const container = document.getElementById(`probs-${name}`);
    container.innerHTML = "";
    ACTION_NAMES.forEach((lbl, idx) => {
      const row = document.createElement("div");
      row.className = "prob-row";
      row.id = `prow-${name}-${idx}`;
      row.innerHTML = `
        <span class="prob-name">${lbl}</span>
        <div class="prob-track"><div class="prob-fill" id="pfill-${name}-${idx}" style="width:25%;background:${ACTION_COLORS[idx]}"></div></div>
        <span class="prob-pct" id="ppct-${name}-${idx}">25.0%</span>
      `;
      container.appendChild(row);
    });
  }
}

function refreshPolicyState(name) {
  const model = state.weights.seeds[state.seed][name];
  const raw = state.obs[name].slice();
  if (state.blind) {
    raw[0] = 0;
    raw[1] = 0;
    raw[2] = 0;
    raw[3] = 0;
  }
  const out = forwardPolicy(model, raw);
  state.lastProbs[name] = out.probs;
  if (name === "fly_wired") state.lastHidden = out.hidden;
  return out;
}

function resetArcade(advanceEpisode = false) {
  if (!state.ready) return;
  if (advanceEpisode) state.episodeCounter += 1;
  const sc = SCENARIOS[state.scenario];
  const runSeed = parseInt(state.seed, 10) + state.episodeCounter * 101;
  state.frame = 0;
  state.brainPeaks.fill(0);
  state.ripples = [];
  for (const name of MODELS) {
    const env = new FlySwatterEnvJS({
      swatterSpeed: sc.speed,
      swatterCount: sc.count,
      enableSugar: state.sugar,
    });
    state.obs[name] = env.reset(runSeed);
    state.envs[name] = env;
    state.done[name] = false;
    state.lastAction[name] = 0;
    state.lastJump[name] = -99;
    state.squashFrame[name] = -99;
    refreshPolicyState(name);
  }
  drawAll();
}

function stepArcade() {
  if (!state.ready) return;
  if (MODELS.every((m) => state.done[m])) {
    // Pause briefly, then loop cleanly.
    state.frame += 1;
    if (state.frame > 0 && state.frame % 45 === 0) resetArcade(true);
    return;
  }
  state.frame += 1;
  for (const name of MODELS) {
    if (state.done[name]) continue;
    const out = refreshPolicyState(name);
    const action = argmax(out.probs);
    state.lastAction[name] = action;
    if (action === 3 && state.envs[name].cooldown === 0) {
      state.lastJump[name] = state.frame;
    }
    if (name === "fly_wired" && state.lastHidden) {
      BRAIN_GROUPS.forEach((g, gi) => {
        const idxs = state.weights.brain_groups[g.key];
        let mx = 0;
        for (let k = 0; k < idxs.length; k++) {
          const av = Math.abs(state.lastHidden[idxs[k]]);
          if (av > mx) mx = av;
        }
        const norm = Math.min(1, mx / g.scale);
        state.brainPeaks[gi] = Math.max(norm, state.brainPeaks[gi] * 0.9);
      });
    }
    const res = state.envs[name].step(action);
    state.obs[name] = res.obs;
    state.done[name] = res.done;
    if (res.squashed && state.squashFrame[name] < 0) state.squashFrame[name] = state.frame;
  }
}

function drawArena(name) {
  const canvas = document.getElementById(`canvas-${name}`);
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const env = state.envs[name];

  // Tabletop background
  ctx.fillStyle = "#cee0d2";
  ctx.fillRect(0, 0, w, h);

  // Subtle grid
  ctx.strokeStyle = "#b9d0bf";
  ctx.lineWidth = 1;
  for (let gx = 1; gx < 6; gx++) {
    const x = (gx * w) / 6;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }
  for (let gy = 1; gy < 5; gy++) {
    const y = (gy * h) / 5;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  // Click ripples
  for (const rp of state.ripples) {
    const age = state.frame - rp.frame;
    if (age >= 0 && age < 20) {
      const alpha = 1 - age / 20;
      ctx.strokeStyle = `rgba(244, 63, 94, ${alpha * 0.7})`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(rp.x * w, rp.y * h, 6 + age * 1.4, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  // Swatters & expanding shadow
  for (const s of env.swatters) {
    if (!s.active) continue;
    const sx = s.x * w;
    const sy = s.y * h;
    const rad = Math.max(6, s.radius * w);
    ctx.fillStyle = s.custom ? "rgba(210, 48, 96, 0.25)" : "rgba(220, 46, 46, 0.22)";
    ctx.beginPath();
    ctx.ellipse(sx, sy + rad * 0.75, rad * 1.9, rad * 0.95, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = s.custom ? "rgba(244, 63, 94, 0.55)" : "rgba(200, 46, 46, 0.35)";
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = s.custom ? "#be123c" : "#b02c30";
    ctx.beginPath();
    ctx.arc(sx, sy, Math.max(4, rad * 0.52), 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = s.custom ? "#fda4af" : "#ff8076";
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  // Sugar drop
  if (env.sugar !== null) {
    const gx = env.sugar.x * w;
    const gy = env.sugar.y * h;
    ctx.fillStyle = "#f5be34";
    ctx.beginPath();
    ctx.arc(gx, gy, 7.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#fff4b9";
    ctx.beginPath();
    ctx.arc(gx - 1.5, gy - 1.5, 3, 0, Math.PI * 2);
    ctx.fill();
  }

  // Fly & jump trail
  const fx = env.flyX * w;
  const fy = env.flyY * h;
  const cosA = Math.cos(env.heading);
  const sinA = Math.sin(env.heading);
  const sideX = -sinA;
  const sideY = cosA;

  const jAge = state.frame - state.lastJump[name];
  if (jAge >= 0 && jAge < 10) {
    for (let k = 1; k <= 5; k++) {
      ctx.fillStyle = k <= 2 ? "#f43f5e" : "#38c8fa";
      ctx.beginPath();
      ctx.arc(fx - cosA * k * 6.5, fy - sinA * k * 6.5, Math.max(1.5, 6 - k), 0, Math.PI * 2);
      ctx.fill();
    }
  }

  const flap = Math.sin(state.frame * 0.9) * 3.5;
  for (const sign of [-1, 1]) {
    const wx = fx + sideX * sign * 8;
    const wy = fy + sideY * sign * 8 - sign * flap;
    ctx.fillStyle = "rgba(248, 252, 244, 0.94)";
    ctx.strokeStyle = "#8ca5a0";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.ellipse(wx, wy, 7, 5, env.heading, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  ctx.strokeStyle = "#182a36";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(fx, fy);
  ctx.lineTo(fx + cosA * 12, fy + sinA * 12);
  ctx.stroke();

  ctx.fillStyle = "#1e323e";
  ctx.beginPath();
  ctx.arc(fx, fy, 6, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = MODEL_COLORS[name];
  ctx.beginPath();
  ctx.arc(fx, fy, 3, 0, Math.PI * 2);
  ctx.fill();

  // Squash ring
  if (env.squashed) {
    const age = Math.max(0, state.frame - state.squashFrame[name]);
    const rr = 16 + Math.min(20, age * 2);
    ctx.strokeStyle = "#ff4848";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(fx, fy, rr, 0, Math.PI * 2);
    ctx.stroke();
    if (age < 10) {
      ctx.strokeStyle = "rgba(255, 195, 120, 0.85)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(fx, fy, Math.max(5, rr - 8), 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  // Blindfold tag
  if (state.blind) {
    ctx.fillStyle = "rgba(18, 26, 40, 0.88)";
    ctx.fillRect(8, 8, 166, 20);
    ctx.fillStyle = "#ffdc78";
    ctx.font = "bold 11px ui-monospace, Consolas, monospace";
    ctx.fillText("BLINDFOLD: LC4/LPLC2 = 0", 14, 22);
  }
}

function drawBrain() {
  const canvas = document.getElementById("canvas-brain");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = "#0b131f";
  ctx.fillRect(0, 0, w, h);

  const hn = state.lastHidden;
  const gfFlash = state.frame - state.lastJump.fly_wired >= 0 && state.frame - state.lastJump.fly_wired < 9;
  document.getElementById("gf-flash").classList.toggle("on", gfFlash);

  const nG = BRAIN_GROUPS.length;
  const pad = 4;
  const gap = 5;
  const colW = Math.floor((w - pad * 2 - gap * (nG - 1)) / nG);
  const boxH = h - 22;

  BRAIN_GROUPS.forEach((g, gi) => {
    const bx = pad + gi * (colW + gap);
    const by = 2;
    const isGf = gi === 5 && gfFlash;

    ctx.fillStyle = "#111d2c";
    ctx.fillRect(bx, by, colW, boxH);

    // Subtle baseline grid
    ctx.strokeStyle = "#1e2e42";
    ctx.lineWidth = 1;
    for (const frac of [0.25, 0.5, 0.75]) {
      const gy = by + boxH - boxH * frac;
      ctx.beginPath();
      ctx.moveTo(bx + 2, gy);
      ctx.lineTo(bx + colW - 2, gy);
      ctx.stroke();
    }

    const sampleIdxs = state.brainSamples[g.key];
    const allIdxs = state.weights.brain_groups[g.key];
    const nBars = sampleIdxs.length;
    const barGap = 1;
    const barW = Math.max(2, Math.floor((colW - 6 - barGap * (nBars - 1)) / nBars));
    const startX = bx + Math.floor((colW - (nBars * barW + (nBars - 1) * barGap)) / 2);
    const maxBarH = boxH - 22;
    const [cr, cg, cb] = g.color;

    for (let bi = 0; bi < nBars; bi++) {
      const val = hn ? Math.abs(hn[sampleIdxs[bi]]) : 0;
      const nv = Math.max(0, Math.min(1, val / g.scale));
      const bh = Math.max(2, Math.round(nv * maxBarH));
      const rx = startX + bi * (barW + barGap);
      const ry = by + boxH - 3 - bh;
      if (isGf && bi < 2) {
        ctx.fillStyle = "#ff5c8a";
      } else {
        const mix = 0.35 + 0.65 * nv;
        const r = Math.min(255, Math.round(cr * mix + (255 - cr) * 0.18 * nv));
        const gr = Math.min(255, Math.round(cg * mix + (255 - cg) * 0.18 * nv));
        const b = Math.min(255, Math.round(cb * mix + (255 - cb) * 0.18 * nv));
        ctx.fillStyle = `rgb(${r},${gr},${b})`;
      }
      ctx.fillRect(rx, ry, barW, bh);
    }

    // Peak-hold line
    const peakY = by + boxH - 3 - Math.round(state.brainPeaks[gi] * maxBarH);
    ctx.strokeStyle = `rgb(${cr},${cg},${cb})`;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(bx + 3, peakY);
    ctx.lineTo(bx + colW - 3, peakY);
    ctx.stroke();

    // Numeric readout
    let rawPeak = 0;
    if (hn) {
      for (let k = 0; k < allIdxs.length; k++) {
        const av = Math.abs(hn[allIdxs[k]]);
        if (av > rawPeak) rawPeak = av;
      }
    }
    const numTxt =
      g.driveIdx >= 0
        ? `x:${(state.blind ? 0 : state.obs.fly_wired[g.driveIdx]).toFixed(2)}`
        : rawPeak.toFixed(3);
    ctx.fillStyle = rawPeak > 0.005 ? `rgb(${cr},${cg},${cb})` : "#8298af";
    ctx.font = "10.5px ui-monospace, Consolas, monospace";
    ctx.fillText(numTxt, bx + 4, by + 13);

    // Border
    ctx.strokeStyle = isGf ? "#f43f5e" : "#2e4660";
    ctx.lineWidth = isGf ? 1.5 : 1;
    ctx.strokeRect(bx + 0.5, by + 0.5, colW - 1, boxH - 1);

    // Group label
    ctx.fillStyle = "#bad0e2";
    ctx.font = "11px ui-monospace, Consolas, monospace";
    ctx.textAlign = "center";
    ctx.fillText(g.label, bx + colW / 2, h - 4);
    ctx.textAlign = "left";
  });
}

function updateHUD() {
  for (const name of MODELS) {
    const env = state.envs[name];
    const badge = document.getElementById(`badge-${name}`);
    if (env.squashed) {
      badge.textContent = "SQUASHED";
      badge.className = "status-badge badge-squashed";
    } else if (state.done[name]) {
      badge.textContent = "SURVIVED";
      badge.className = "status-badge badge-alive";
    } else {
      badge.textContent = "ALIVE";
      badge.className = "status-badge badge-alive";
    }

    const stats = document.getElementById(`stats-${name}`);
    const retStr = (env.totalReturn >= 0 ? "+" : "") + env.totalReturn.toFixed(2);
    stats.innerHTML = `
      <div><span class="t-label">Step</span><span class="t-val">${env.stepCount}/${env.maxSteps}</span></div>
      <div><span class="t-label">Dodges</span><span class="t-val">${env.dodges}/${env.encounters}</span></div>
      <div><span class="t-label">Jumps</span><span class="t-val">${env.jumps}</span></div>
      <div><span class="t-label">Return</span><span class="t-val">${retStr}</span></div>
    `;

    if (name !== "fly_wired") {
      const probs = state.lastProbs[name];
      const act = state.lastAction[name];
      document.getElementById(`act-${name}`).textContent = `last: ${ACTION_NAMES[act]}`;
      probs.forEach((p, idx) => {
        document.getElementById(`pfill-${name}-${idx}`).style.width = `${(p * 100).toFixed(1)}%`;
        document.getElementById(`ppct-${name}-${idx}`).textContent = `${(p * 100).toFixed(1)}%`;
        document
          .getElementById(`prow-${name}-${idx}`)
          .classList.toggle("selected", idx === act && !state.done[name]);
      });
    }
  }
}

function drawAll() {
  if (!state.ready) return;
  for (const name of MODELS) drawArena(name);
  drawBrain();
  updateHUD();
}

function loop(ts) {
  if (!state.lastTs) state.lastTs = ts;
  const dt = Math.min(0.1, (ts - state.lastTs) / 1000);
  state.lastTs = ts;

  if (state.ready && !state.paused) {
    const stepRate = state.slow ? 7.5 : 30;
    state.tickAccum += dt * stepRate;
    let steps = 0;
    while (state.tickAccum >= 1 && steps < 4) {
      stepArcade();
      state.tickAccum -= 1;
      steps += 1;
    }
    drawAll();
  }
  requestAnimationFrame(loop);
}

function fmtMS(obj, digits = 3, pct = false) {
  if (pct) return `${(obj.mean * 100).toFixed(1)}% &plusmn; ${(obj.std * 100).toFixed(1)}%`;
  return `${obj.mean.toFixed(digits)} &plusmn; ${obj.std.toFixed(digits)}`;
}

function renderResultsTables(res) {
  const parityEl = document.getElementById("kpi-parity");
  if (typeof res.js_parity_max_abs_diff === "number") {
    parityEl.textContent = res.js_parity_max_abs_diff.toExponential(1);
  }

  const modelLabels = [
    ["fly_wired", "Fly-Wired"],
    ["random_sparse", "Random-Sparse"],
    ["dense", "Dense MLP"],
  ];

  for (const sc of ["normal", "fast", "multi"]) {
    const tbl = document.getElementById(`tbl-${sc}`);
    const rows = modelLabels
      .map(([key, lbl]) => {
        const d = res.ood[sc][key];
        const cls = key === "fly_wired" ? ' class="highlight"' : "";
        return `<tr${cls}>
          <td>${lbl}</td>
          <td>${fmtMS(d.return, 3)}</td>
          <td>${fmtMS(d.dodge_rate, 1, true)}</td>
          <td>${fmtMS(d.squash_rate, 1, true)}</td>
          <td>${fmtMS(d.survival, 1)}</td>
          <td>${d.jump_pct.mean.toFixed(1)}% &plusmn; ${d.jump_pct.std.toFixed(1)}%</td>
        </tr>`;
      })
      .join("");
    tbl.innerHTML = `
      <thead><tr><th>Model</th><th>Return</th><th>Dodge Rate</th><th>Squash</th><th>Survival</th><th>Jump %</th></tr></thead>
      <tbody>${rows}</tbody>
    `;
  }

  const eyeRows = [];
  for (const [key, lbl] of modelLabels) {
    for (const cond of ["normal", "blindfolded"]) {
      const d = res.eye_ablation[key][cond];
      const cls = key === "fly_wired" ? ' class="highlight"' : "";
      eyeRows.push(`<tr${cls}>
        <td>${lbl}</td>
        <td>${cond === "normal" ? "Normal" : "Blindfolded"}</td>
        <td>${fmtMS(d.return, 3)}</td>
        <td>${fmtMS(d.dodge_rate, 1, true)}</td>
        <td>${fmtMS(d.squash_rate, 1, true)}</td>
        <td>${fmtMS(d.survival, 1)}</td>
      </tr>`);
    }
  }
  document.getElementById("tbl-eye").innerHTML = `
    <thead><tr><th>Model</th><th>Condition</th><th>Return</th><th>Dodge Rate</th><th>Squash</th><th>Survival</th></tr></thead>
    <tbody>${eyeRows.join("")}</tbody>
  `;

  const baseRows = [];
  for (const sc of ["normal", "fast", "multi"]) {
    for (const [key, lbl] of [
      ["heuristic", "Looming Heuristic"],
      ["random", "Random"],
      ["cruise", "Always Cruise"],
      ["left", "Always Left"],
      ["right", "Always Right"],
    ]) {
      const b = res.baselines[sc][key];
      baseRows.push(`<tr>
        <td>${lbl}</td>
        <td>${SCENARIOS[sc].label}</td>
        <td>${b.return.toFixed(3)}</td>
        <td>${(b.dodge_rate * 100).toFixed(1)}%</td>
        <td>${(b.squash_rate * 100).toFixed(1)}%</td>
        <td>${b.survival.toFixed(1)}</td>
        <td>${b.encounters.toFixed(2)}</td>
      </tr>`);
    }
  }
  document.getElementById("tbl-baselines").innerHTML = `
    <thead><tr><th>Baseline</th><th>Scenario</th><th>Return</th><th>Dodge Rate</th><th>Squash</th><th>Survival</th><th>Encounters</th></tr></thead>
    <tbody>${baseRows.join("")}</tbody>
  `;
}

function bindUI() {
  const btnPlay = document.getElementById("btn-play");
  const btnSlow = document.getElementById("btn-slow");
  const btnRestart = document.getElementById("btn-restart");
  const btnBlind = document.getElementById("btn-blind");
  const btnSugar = document.getElementById("btn-sugar");
  const selScenario = document.getElementById("sel-scenario");
  const selSeed = document.getElementById("sel-seed");

  const syncPlay = () => {
    btnPlay.textContent = state.paused ? "Play" : "Pause";
    btnPlay.classList.toggle("active", !state.paused);
  };
  const syncBlind = () => {
    btnBlind.textContent = `Blindfold: ${state.blind ? "ON" : "OFF"}`;
    btnBlind.classList.toggle("warn-active", state.blind);
  };
  const syncSugar = () => {
    btnSugar.textContent = `Sugar: ${state.sugar ? "ON" : "OFF"}`;
    btnSugar.classList.toggle("active", state.sugar);
  };

  btnPlay.addEventListener("click", () => {
    state.paused = !state.paused;
    syncPlay();
  });
  btnSlow.addEventListener("click", () => {
    state.slow = !state.slow;
    btnSlow.classList.toggle("active", state.slow);
  });
  btnRestart.addEventListener("click", () => resetArcade(true));
  btnBlind.addEventListener("click", () => {
    state.blind = !state.blind;
    syncBlind();
    if (state.ready) {
      for (const name of MODELS) refreshPolicyState(name);
      drawAll();
    }
  });
  btnSugar.addEventListener("click", () => {
    state.sugar = !state.sugar;
    syncSugar();
    resetArcade(false);
  });
  selScenario.addEventListener("change", () => {
    state.scenario = selScenario.value;
    resetArcade(false);
  });
  selSeed.addEventListener("change", () => {
    state.seed = selSeed.value;
    resetArcade(false);
  });

  // Click anywhere inside any arena to launch an aimed swatter at ALL 3 flies!
  for (const name of MODELS) {
    const canvas = document.getElementById(`canvas-${name}`);
    canvas.addEventListener("click", (ev) => {
      if (!state.ready) return;
      const rect = canvas.getBoundingClientRect();
      const nx = (ev.clientX - rect.left) / rect.width;
      const ny = (ev.clientY - rect.top) / rect.height;
      for (const m of MODELS) {
        if (!state.done[m]) state.envs[m].spawnAimedSwatter(nx, ny);
      }
      state.ripples.push({ x: nx, y: ny, frame: state.frame });
      drawAll();
    });
  }

  window.addEventListener("keydown", (ev) => {
    if (ev.target.tagName === "SELECT" || ev.target.tagName === "INPUT") return;
    if (ev.code === "Space") {
      ev.preventDefault();
      state.paused = !state.paused;
      syncPlay();
    } else if (ev.key === "s" || ev.key === "S") {
      state.slow = !state.slow;
      btnSlow.classList.toggle("active", state.slow);
    } else if (ev.key === "r" || ev.key === "R") {
      resetArcade(true);
    } else if (ev.key === "b" || ev.key === "B") {
      state.blind = !state.blind;
      syncBlind();
      if (state.ready) {
        for (const name of MODELS) refreshPolicyState(name);
        drawAll();
      }
    } else if (ev.key === "g" || ev.key === "G") {
      state.sugar = !state.sugar;
      syncSugar();
      resetArcade(false);
    }
  });

  // Plot lightbox
  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  document.querySelectorAll(".plot-card img").forEach((img) => {
    img.addEventListener("click", () => {
      lbImg.src = img.src;
      lbImg.alt = img.alt;
      lb.hidden = false;
    });
  });
  lb.addEventListener("click", () => {
    lb.hidden = true;
  });
}

async function init() {
  setupProbRows();
  bindUI();
  const statusEl = document.getElementById("load-status");
  try {
    const [wRes, rRes] = await Promise.all([
      fetch("assets/weights.json"),
      fetch("assets/results_summary.json"),
    ]);
    if (!wRes.ok || !rRes.ok) throw new Error(`HTTP ${wRes.status}/${rRes.status}`);
    state.weights = await wRes.json();
    state.results = await rRes.json();
    for (const g of BRAIN_GROUPS) {
      state.brainSamples[g.key] = sampleIndices(state.weights.brain_groups[g.key], 14);
    }
    state.seed = String(state.weights.default_seed || 11);
    document.getElementById("sel-seed").value = state.seed;
    state.ready = true;

    renderResultsTables(state.results);
    resetArcade(false);
    statusEl.textContent = "Live: real PyTorch weights loaded (3 seeds, parity verified)";
    requestAnimationFrame(loop);
  } catch (err) {
    statusEl.textContent = `Failed to load assets: ${err.message}. Serve docs/ over HTTP.`;
    statusEl.classList.add("error");
    console.error(err);
  }
}

init();
