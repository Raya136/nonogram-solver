// Weighted-projection nonogram solver (make.fun nonogram-solver-01).
//
// Pipeline per puzzle (each stage only runs if the previous failed):
//  1. Exact boolean line propagation (base state).
//  2. Loopy belief propagation: row/column log-odds messages updated by
//     forward/backward DPs over clue placements weighted by the other
//     factor's messages; damping + gentle annealing.
//  3. ICM repair (alternating min-cost line projections) and min-conflicts
//     local search from the BP rounding; region repair frees violated
//     lines and exact-solves that subproblem.
//  4. Decimation (fix confident cells in adaptive batches with exact
//     propagation) and bounded DFS; BP-guided decimation re-runs short BP
//     with fixed cells clamped between batches.
//  5. Further BP runs with deterministic jitter, then a long local search.
//
// A single deterministic work budget (line-DP calls) per puzzle caps the
// total effort of all stages; nothing reads the clock, so two runs are
// byte-identical.

import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.INPUT_DIR ?? process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.OUTPUT_DIR ?? process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------- puzzle parsing ----------------

function parsePuzzle(text) {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const clue = (s) => {
    const v = s.split(/\s+/).map(Number);
    return v.length === 1 && v[0] === 0 ? [] : v;
  };
  const rows = [];
  const cols = [];
  for (let r = 0; r < H; r++) rows.push(clue(lines[1 + r]));
  for (let c = 0; c < W; c++) cols.push(clue(lines[1 + H + c]));
  return { W, H, rows, cols };
}

function cluesOfLine(cells) {
  const out = [];
  let run = 0;
  for (const v of cells) {
    if (v) run++;
    else if (run) { out.push(run); run = 0; }
  }
  if (run) out.push(run);
  return out;
}

function gridValid(W, H, rows, cols, g) {
  for (let r = 0; r < H; r++) {
    const line = [];
    for (let c = 0; c < W; c++) line.push(g[r * W + c]);
    const cl = cluesOfLine(line);
    if (cl.length !== rows[r].length || cl.some((v, i) => v !== rows[r][i])) return false;
  }
  for (let c = 0; c < W; c++) {
    const line = [];
    for (let r = 0; r < H; r++) line.push(g[r * W + c]);
    const cl = cluesOfLine(line);
    if (cl.length !== cols[c].length || cl.some((v, i) => v !== cols[c][i])) return false;
  }
  return true;
}

// ---------------- soft line projection (weighted DP) ----------------

// Scratch buffers reused across DP calls (single-threaded, non-reentrant).
const scratch = { f: [], i: [], u: [] };
function fbuf(idx, size) {
  let b = scratch.f[idx];
  if (!b || b.length < size) { b = new Float64Array(size); scratch.f[idx] = b; }
  return b;
}
function ibuf(idx, size) {
  let b = scratch.i[idx];
  if (!b || b.length < size) { b = new Int32Array(size); scratch.i[idx] = b; }
  return b;
}
function ubuf(idx, size) {
  let b = scratch.u[idx];
  if (!b || b.length < size) { b = new Uint8Array(size); scratch.u[idx] = b; }
  return b;
}

function linePost(clue, a, e) {
  const n = a.length;
  const k = clue.length;
  const A = fbuf(0, n);
  const E = fbuf(1, n);
  for (let i = 0; i < n; i++) {
    const m = Math.max(a[i], e[i]);
    if (!(m > 0)) return null;
    A[i] = a[i] / m;
    E[i] = e[i] / m;
  }
  if (k === 0) {
    for (let i = 0; i < n; i++) if (E[i] === 0) return null;
    const z = fbuf(7, n);
    z.fill(0, 0, n);
    return z.subarray(0, n);
  }
  const PA = fbuf(2, n + 1);
  const ZC = ibuf(0, n + 1);
  PA[0] = 1;
  for (let i = 0; i < n; i++) {
    PA[i + 1] = PA[i] * (A[i] === 0 ? 1 : A[i]);
    ZC[i + 1] = ZC[i] + (A[i] === 0 ? 1 : 0);
  }
  const bw = (s, b) => (ZC[s + b] - ZC[s] > 0 ? 0 : PA[s + b] / PA[s]);

  const W1 = n + 1;
  const Ef = fbuf(3, (k + 1) * W1);
  const Bf = fbuf(4, (k + 1) * W1);
  Ef.fill(0, 0, (k + 1) * W1);
  Bf.fill(0, 0, (k + 1) * W1);
  Ef[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      if (j > 0) {
        const b = clue[j - 1];
        if (i >= b) Bf[j * W1 + i] = Ef[(j - 1) * W1 + (i - b)] * bw(i - b, b);
      }
      if (i > 0) Ef[j * W1 + i] = (Ef[j * W1 + i - 1] + Bf[j * W1 + i - 1]) * E[i - 1];
    }
  }
  const Rb = fbuf(5, (k + 1) * W1);
  Rb.fill(0, 0, (k + 1) * W1);
  Rb[k * W1 + n] = 1;
  for (let i = n - 1; i >= 0; i--) Rb[k * W1 + i] = E[i] * Rb[k * W1 + i + 1];
  for (let j = k - 1; j >= 0; j--) {
    const b = clue[j];
    for (let i = n; i >= 0; i--) {
      let v = 0;
      if (i < n) v += E[i] * Rb[j * W1 + i + 1];
      if (i + b <= n) {
        const sep = i + b === n ? Rb[(j + 1) * W1 + n] : E[i + b] * Rb[(j + 1) * W1 + i + b + 1];
        v += bw(i, b) * sep;
      }
      Rb[j * W1 + i] = v;
    }
  }
  const Z = Ef[k * W1 + n] + Bf[k * W1 + n];
  if (!(Z > 0)) return null;
  const diff = fbuf(6, n + 1);
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    for (let s = 0; s + b <= n; s++) {
      const before = Ef[j * W1 + s];
      if (before === 0) continue;
      const wgt = bw(s, b);
      if (wgt === 0) continue;
      const after = s + b === n ? Rb[(j + 1) * W1 + n] : E[s + b] * Rb[(j + 1) * W1 + s + b + 1];
      const term = before * wgt * after;
      if (term !== 0) { diff[s] += term; diff[s + b] -= term; }
    }
  }
  const post = fbuf(7, n);
  let run = 0;
  for (let i = 0; i < n; i++) { run += diff[i]; post[i] = run / Z; }
  return post.subarray(0, n);
}

// ---------------- min-cost line projection ----------------

function lineProject(clue, cF, cE) {
  const n = cF.length;
  const k = clue.length;
  const out = new Uint8Array(n);
  if (k === 0) return out;
  const prefF = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) prefF[i + 1] = prefF[i] + cF[i];
  const W1 = n + 1;
  const INF = Infinity;
  const F = new Float64Array((k + 1) * W1).fill(INF);
  const B = new Float64Array((k + 1) * W1).fill(INF);
  const fromB = new Uint8Array((k + 1) * W1);
  F[0] = 0;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      if (j > 0) {
        const b = clue[j - 1];
        if (i >= b && F[(j - 1) * W1 + (i - b)] < INF) {
          B[j * W1 + i] = F[(j - 1) * W1 + (i - b)] + (prefF[i] - prefF[i - b]);
        }
      }
      if (i > 0) {
        const viaF = F[j * W1 + i - 1];
        const viaB = B[j * W1 + i - 1];
        if (viaB < viaF) { F[j * W1 + i] = viaB + cE[i - 1]; fromB[j * W1 + i] = 1; }
        else F[j * W1 + i] = viaF + cE[i - 1];
      }
    }
  }
  let j = k;
  let i = n;
  let modeB = B[k * W1 + n] < F[k * W1 + n];
  while (i > 0) {
    if (modeB) {
      const b = clue[j - 1];
      for (let t = i - b; t < i; t++) out[t] = 1;
      i -= b;
      j -= 1;
      modeB = false;
    } else {
      out[i - 1] = 0;
      modeB = fromB[j * W1 + i] === 1;
      i -= 1;
    }
  }
  return out;
}

// ---------------- hard line analysis (boolean reachability) ----------------

function lineHard(clue, st) {
  const n = st.length;
  const k = clue.length;
  const prefE = ibuf(1, n + 1);
  for (let i = 0; i < n; i++) prefE[i + 1] = prefE[i] + (st[i] === 0 ? 1 : 0);
  const blockOK = (s, b) => prefE[s + b] - prefE[s] === 0;
  const W1 = n + 1;
  const Ef = ubuf(0, (k + 1) * W1);
  const Bf = ubuf(1, (k + 1) * W1);
  Ef.fill(0, 0, (k + 1) * W1);
  Bf.fill(0, 0, (k + 1) * W1);
  Ef[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      if (j > 0) {
        const b = clue[j - 1];
        if (i >= b && Ef[(j - 1) * W1 + (i - b)] && blockOK(i - b, b)) Bf[j * W1 + i] = 1;
      }
      if (i > 0 && st[i - 1] !== 1 && (Ef[j * W1 + i - 1] || Bf[j * W1 + i - 1])) Ef[j * W1 + i] = 1;
    }
  }
  const L = (j, i) => Ef[j * W1 + i] || Bf[j * W1 + i];
  if (!L(k, n)) return null;
  const Rb = ubuf(2, (k + 1) * W1);
  Rb.fill(0, 0, (k + 1) * W1);
  Rb[k * W1 + n] = 1;
  for (let i = n - 1; i >= 0; i--) if (st[i] !== 1 && Rb[k * W1 + i + 1]) Rb[k * W1 + i] = 1;
  for (let j = k - 1; j >= 0; j--) {
    const b = clue[j];
    for (let i = n; i >= 0; i--) {
      let v = 0;
      if (i < n && st[i] !== 1 && Rb[j * W1 + i + 1]) v = 1;
      if (!v && i + b <= n && blockOK(i, b)) {
        if (i + b === n) v = Rb[(j + 1) * W1 + n];
        else if (st[i + b] !== 1) v = Rb[(j + 1) * W1 + i + b + 1];
      }
      Rb[j * W1 + i] = v;
    }
  }
  const canF = ubuf(3, n);
  const canE = ubuf(4, n);
  canF.fill(0, 0, n);
  canE.fill(0, 0, n);
  for (let t = 0; t < n; t++) {
    if (st[t] !== 1) {
      for (let j = 0; j <= k; j++) if (L(j, t) && Rb[j * W1 + t + 1]) { canE[t] = 1; break; }
    }
  }
  const diffF = ibuf(2, n + 1);
  diffF.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    for (let s = 0; s + b <= n; s++) {
      if (!Ef[j * W1 + s] || !blockOK(s, b)) continue;
      const after = s + b === n ? Rb[(j + 1) * W1 + n] : st[s + b] !== 1 && Rb[(j + 1) * W1 + s + b + 1];
      if (after) { diffF[s]++; diffF[s + b]--; }
    }
  }
  let run = 0;
  for (let t = 0; t < n; t++) { run += diffF[t]; if (run > 0 && st[t] !== 0) canF[t] = 1; }
  return { canF: canF.subarray(0, n), canE: canE.subarray(0, n) };
}

// Exact propagation with a dirty-line worklist. Mutates st; false on
// contradiction. budget.count incremented per lineHard call.
function propagate(W, H, rows, cols, st, budget, seedRows, seedCols) {
  const rowQ = new Uint8Array(H);
  const colQ = new Uint8Array(W);
  const queue = [];
  const pushRow = (r) => { if (!rowQ[r]) { rowQ[r] = 1; queue.push(r); } };
  const pushCol = (c) => { if (!colQ[c]) { colQ[c] = 1; queue.push(H + c); } };
  if (seedRows) for (const r of seedRows) pushRow(r);
  else for (let r = 0; r < H; r++) pushRow(r);
  if (seedCols) for (const c of seedCols) pushCol(c);
  else for (let c = 0; c < W; c++) pushCol(c);
  const line = new Int8Array(Math.max(W, H));
  let head = 0;
  while (head < queue.length) {
    const item = queue[head++];
    if (item < H) {
      const r = item;
      rowQ[r] = 0;
      for (let c = 0; c < W; c++) line[c] = st[r * W + c];
      budget.count++;
      const res = lineHard(rows[r], line.subarray(0, W));
      if (!res) return false;
      for (let c = 0; c < W; c++) {
        const idx = r * W + c;
        if (st[idx] !== -1) continue;
        if (!res.canF[c] && !res.canE[c]) return false;
        if (!res.canF[c]) { st[idx] = 0; pushCol(c); }
        else if (!res.canE[c]) { st[idx] = 1; pushCol(c); }
      }
    } else {
      const c = item - H;
      colQ[c] = 0;
      for (let r = 0; r < H; r++) line[r] = st[r * W + c];
      budget.count++;
      const res = lineHard(cols[c], line.subarray(0, H));
      if (!res) return false;
      for (let r = 0; r < H; r++) {
        const idx = r * W + c;
        if (st[idx] !== -1) continue;
        if (!res.canF[r] && !res.canE[r]) return false;
        if (!res.canF[r]) { st[idx] = 0; pushRow(r); }
        else if (!res.canE[r]) { st[idx] = 1; pushRow(r); }
      }
    }
  }
  return true;
}

// ---------------- belief propagation ----------------

const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const logit = (p) => Math.log(p / (1 - p));
const clampP = (p) => Math.min(1 - 1e-9, Math.max(1e-9, p));
const clampL = (x) => (x > 16 ? 16 : x < -16 ? -16 : x);

function solveBP(W, H, rows, cols, opts) {
  const { sweeps, damp, annealFrom, annealFactor, initM, fixed, budget } = opts;
  const N = W * H;
  const mR = new Float64Array(N);
  const mC = new Float64Array(N);
  if (initM) { mR.set(initM); mC.set(initM); }
  if (fixed) {
    for (let i = 0; i < N; i++) {
      if (fixed[i] === 1) { mR[i] = 8; mC[i] = 8; }
      else if (fixed[i] === 0) { mR[i] = -8; mC[i] = -8; }
    }
  }
  const maxN = Math.max(W, H);
  const a = new Float64Array(maxN);
  const e = new Float64Array(maxN);
  const grid = new Uint8Array(N);
  const belief = () => {
    const L = new Float64Array(N);
    for (let i = 0; i < N; i++) L[i] = mR[i] + mC[i];
    return L;
  };
  let lastKey = '';
  let stale = 0;
  for (let s = 0; s < sweeps; s++) {
    if (budget && budget.count > budget.limit) break;
    if (budget) budget.count += W + H;
    const anneal = s >= annealFrom ? annealFactor : 1;
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const idx = r * W + c;
        if (fixed && fixed[idx] !== -1) { a[c] = fixed[idx]; e[c] = 1 - fixed[idx]; }
        else { const w = sigmoid(mC[idx]); a[c] = w; e[c] = 1 - w; }
      }
      const post = linePost(rows[r], a.subarray(0, W), e.subarray(0, W));
      if (!post) continue;
      for (let c = 0; c < W; c++) {
        const idx = r * W + c;
        if (fixed && fixed[idx] !== -1) continue;
        const msg = logit(clampP(post[c])) - mC[idx];
        mR[idx] = clampL(((1 - damp) * mR[idx] + damp * msg) * anneal);
      }
    }
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) {
        const idx = r * W + c;
        if (fixed && fixed[idx] !== -1) { a[r] = fixed[idx]; e[r] = 1 - fixed[idx]; }
        else { const w = sigmoid(mR[idx]); a[r] = w; e[r] = 1 - w; }
      }
      const post = linePost(cols[c], a.subarray(0, H), e.subarray(0, H));
      if (!post) continue;
      for (let r = 0; r < H; r++) {
        const idx = r * W + c;
        if (fixed && fixed[idx] !== -1) continue;
        const msg = logit(clampP(post[r])) - mR[idx];
        mC[idx] = clampL(((1 - damp) * mC[idx] + damp * msg) * anneal);
      }
    }
    if (s % 3 === 2 || s === sweeps - 1) {
      for (let i = 0; i < N; i++) grid[i] = mR[i] + mC[i] > 0 ? 1 : 0;
      if (gridValid(W, H, rows, cols, grid)) return { grid: Uint8Array.from(grid), L: belief(), solved: true };
      const key = grid.join('');
      if (key === lastKey) { if (++stale >= 10) break; } else { stale = 0; lastKey = key; }
    }
  }
  for (let i = 0; i < N; i++) grid[i] = mR[i] + mC[i] > 0 ? 1 : 0;
  return { grid: Uint8Array.from(grid), L: belief(), solved: gridValid(W, H, rows, cols, grid) };
}

// ---------------- ICM repair ----------------

function repair(W, H, rows, cols, gridIn, L, iters, fixed, budget) {
  const grid = Uint8Array.from(gridIn);
  const maxN = Math.max(W, H);
  const cF = new Float64Array(maxN);
  const cE = new Float64Array(maxN);
  for (let it = 0; it < iters; it++) {
    if (budget && budget.count > budget.limit) break;
    if (budget) budget.count += W + H;
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const idx = r * W + c;
        const l = L[idx];
        cF[c] = l < 0 ? -l : 0;
        cE[c] = l > 0 ? l : 0;
        if (fixed && fixed[idx] === 0) cF[c] = 1e6;
        if (fixed && fixed[idx] === 1) cE[c] = 1e6;
      }
      const proj = lineProject(rows[r], cF.subarray(0, W), cE.subarray(0, W));
      for (let c = 0; c < W; c++) grid[r * W + c] = proj[c];
    }
    if (gridValid(W, H, rows, cols, grid)) return grid;
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) {
        const idx = r * W + c;
        const l = L[idx];
        cF[r] = l < 0 ? -l : 0;
        cE[r] = l > 0 ? l : 0;
        if (fixed && fixed[idx] === 0) cF[r] = 1e6;
        if (fixed && fixed[idx] === 1) cE[r] = 1e6;
      }
      const proj = lineProject(cols[c], cF.subarray(0, H), cE.subarray(0, H));
      for (let r = 0; r < H; r++) grid[r * W + c] = proj[r];
    }
    if (gridValid(W, H, rows, cols, grid)) return grid;
  }
  return null;
}

// ---------------- local search (min-conflicts) ----------------

function localSearch(W, H, rows, cols, gridIn, L, budget, fixed) {
  const grid = Uint8Array.from(gridIn);
  const maxN = Math.max(W, H);
  const cF = new Float64Array(maxN);
  const cE = new Float64Array(maxN);
  let seed = 0x9e3779b9;
  const rand = () => {
    seed = (seed + 0x6d2b79f5) >>> 0;
    let t = seed;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const rowOK = (r) => {
    const line = [];
    for (let c = 0; c < W; c++) line.push(grid[r * W + c]);
    const cl = cluesOfLine(line);
    return cl.length === rows[r].length && cl.every((v, i) => v === rows[r][i]);
  };
  const colOK = (c) => {
    const line = [];
    for (let r = 0; r < H; r++) line.push(grid[r * W + c]);
    const cl = cluesOfLine(line);
    return cl.length === cols[c].length && cl.every((v, i) => v === cols[c][i]);
  };
  let bestViol = Infinity;
  let bestGrid = Uint8Array.from(grid);
  let sinceImprove = 0;
  while (budget.count <= budget.limit) {
    budget.count += 4;
    const viol = [];
    for (let r = 0; r < H; r++) if (!rowOK(r)) viol.push(r);
    for (let c = 0; c < W; c++) if (!colOK(c)) viol.push(H + c);
    if (viol.length === 0) return grid;
    if (viol.length < bestViol) { bestViol = viol.length; bestGrid = Uint8Array.from(grid); sinceImprove = 0; }
    else sinceImprove++;
    if (sinceImprove > 40) {
      for (let p = 0; p < 3; p++) {
        const v = viol[Math.floor(rand() * viol.length)];
        let bestCell = -1;
        let bestAbs = Infinity;
        for (let t = 0; t < 8; t++) {
          const pos = Math.floor(rand() * (v < H ? W : H));
          const idx = v < H ? v * W + pos : pos * W + (v - H);
          if (fixed && fixed[idx] !== -1) continue;
          if (Math.abs(L[idx]) < bestAbs) { bestAbs = Math.abs(L[idx]); bestCell = idx; }
        }
        if (bestCell >= 0) grid[bestCell] ^= 1;
      }
      sinceImprove = 0;
      continue;
    }
    const v = viol[Math.floor(rand() * viol.length)];
    if (v < H) {
      const r = v;
      for (let c = 0; c < W; c++) {
        const idx = r * W + c;
        cF[c] = (grid[idx] ? 0 : 1) + 0.1 * Math.max(0, -L[idx]);
        cE[c] = (grid[idx] ? 1 : 0) + 0.1 * Math.max(0, L[idx]);
        if (fixed && fixed[idx] === 0) cF[c] = 1e6;
        if (fixed && fixed[idx] === 1) cE[c] = 1e6;
      }
      const proj = lineProject(rows[r], cF.subarray(0, W), cE.subarray(0, W));
      for (let c = 0; c < W; c++) grid[r * W + c] = proj[c];
    } else {
      const c = v - H;
      for (let r = 0; r < H; r++) {
        const idx = r * W + c;
        cF[r] = (grid[idx] ? 0 : 1) + 0.1 * Math.max(0, -L[idx]);
        cE[r] = (grid[idx] ? 1 : 0) + 0.1 * Math.max(0, L[idx]);
        if (fixed && fixed[idx] === 0) cF[r] = 1e6;
        if (fixed && fixed[idx] === 1) cE[r] = 1e6;
      }
      const proj = lineProject(cols[c], cF.subarray(0, H), cE.subarray(0, H));
      for (let r = 0; r < H; r++) grid[r * W + c] = proj[r];
    }
  }
  return bestGrid;
}

// ---------------- decimation + DFS finisher ----------------

function decimate(W, H, rows, cols, st, L, budget) {
  const order = [];
  for (let i = 0; i < st.length; i++) if (st[i] === -1) order.push(i);
  order.sort((x, y) => Math.abs(L[y]) - Math.abs(L[x]) || x - y);
  let ptr = 0;
  let batch = 64;
  while (ptr < order.length) {
    if (budget.count > budget.limit) break;
    if (st.every((v) => v !== -1)) break;
    const saved = Int8Array.from(st);
    const seedR = new Set();
    const seedC = new Set();
    const cells = [];
    for (let b = 0; b < batch && ptr + b < order.length; b++) {
      const idx = order[ptr + b];
      if (st[idx] !== -1) continue;
      st[idx] = L[idx] >= 0 ? 1 : 0;
      cells.push(idx);
      seedR.add(Math.floor(idx / W));
      seedC.add(idx % W);
    }
    if (cells.length === 0) { ptr += batch; continue; }
    if (propagate(W, H, rows, cols, st, budget, [...seedR], [...seedC])) {
      ptr += batch;
      batch = Math.min(256, batch * 2);
    } else {
      st.set(saved);
      if (batch > 1) {
        batch = Math.max(1, Math.floor(batch / 4));
      } else {
        const idx = cells[0];
        st[idx] = L[idx] >= 0 ? 0 : 1;
        const r = Math.floor(idx / W);
        const c = idx % W;
        if (!propagate(W, H, rows, cols, st, budget, [r], [c])) {
          st.set(saved);
          break;
        }
        ptr += 1;
        batch = 8;
      }
    }
  }
  return st;
}

function dfsSolve(W, H, rows, cols, st, L, budget) {
  const stack = [{ st, sr: null, sc: null }];
  while (stack.length) {
    const { st: cur, sr, sc } = stack.pop();
    if (budget.count > budget.limit) return null;
    if (!propagate(W, H, rows, cols, cur, budget, sr, sc)) continue;
    let best = -1;
    let bestScore = Infinity;
    for (let i = 0; i < cur.length; i++) {
      if (cur[i] !== -1) continue;
      const score = L ? Math.abs(L[i]) : 0;
      if (score < bestScore) { bestScore = score; best = i; }
    }
    if (best === -1) return cur;
    const r = Math.floor(best / W);
    const c = best % W;
    const first = L && L[best] < 0 ? 0 : 1;
    const b2 = Int8Array.from(cur); b2[best] = 1 - first;
    const b1 = Int8Array.from(cur); b1[best] = first;
    stack.push({ st: b2, sr: [r], sc: [c] });
    stack.push({ st: b1, sr: [r], sc: [c] });
  }
  return null;
}

// Region repair: free cells of violated lines (expanding to uncertain
// cells), fix the rest, exact-solve the region.
function regionRepair(W, H, rows, cols, grid, L, budget) {
  const A = W * H;
  const violR = new Uint8Array(H);
  const violC = new Uint8Array(W);
  for (let r = 0; r < H; r++) {
    const line = [];
    for (let c = 0; c < W; c++) line.push(grid[r * W + c]);
    const cl = cluesOfLine(line);
    if (cl.length !== rows[r].length || cl.some((v, i) => v !== rows[r][i])) violR[r] = 1;
  }
  for (let c = 0; c < W; c++) {
    const line = [];
    for (let r = 0; r < H; r++) line.push(grid[r * W + c]);
    const cl = cluesOfLine(line);
    if (cl.length !== cols[c].length || cl.some((v, i) => v !== cols[c][i])) violC[c] = 1;
  }
  for (const thr of [0, 1.0, 2.0, 3.5]) {
    if (budget.count > budget.limit) break;
    const st = new Int8Array(A);
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const idx = r * W + c;
        const free = violR[r] || violC[c] || (thr > 0 && Math.abs(L[idx]) < thr);
        st[idx] = free ? -1 : grid[idx];
      }
    }
    const sol = dfsSolve(W, H, rows, cols, st, L, budget);
    if (sol) return Uint8Array.from(sol);
  }
  return null;
}

// BP-guided decimation: fix confident batches, refresh BP between batches.
function bpDecimate(W, H, rows, cols, base, L0, budget) {
  const A = W * H;
  const st = Int8Array.from(base);
  let L = L0;
  let batch = 48;
  for (let round = 0; round < 48; round++) {
    if (st.every((v) => v !== -1)) return { st, L };
    if (budget.count > budget.limit) break;
    const unknowns = [];
    for (let i = 0; i < A; i++) if (st[i] === -1) unknowns.push(i);
    unknowns.sort((x, y) => Math.abs(L[y]) - Math.abs(L[x]) || x - y);
    const saved = Int8Array.from(st);
    const seedR = new Set();
    const seedC = new Set();
    const take = Math.min(batch, unknowns.length);
    for (let b = 0; b < take; b++) {
      const idx = unknowns[b];
      st[idx] = L[idx] >= 0 ? 1 : 0;
      seedR.add(Math.floor(idx / W));
      seedC.add(idx % W);
    }
    if (!propagate(W, H, rows, cols, st, budget, [...seedR], [...seedC])) {
      st.set(saved);
      if (batch > 1) { batch = Math.max(1, Math.floor(batch / 4)); continue; }
      const idx = unknowns[0];
      st[idx] = L[idx] >= 0 ? 0 : 1;
      const r = Math.floor(idx / W);
      const c = idx % W;
      if (!propagate(W, H, rows, cols, st, budget, [r], [c])) { st.set(saved); break; }
      batch = 8;
    } else {
      batch = Math.min(192, batch * 2);
    }
    if (st.every((v) => v !== -1)) return { st, L };
    const initM = new Float64Array(A);
    for (let i = 0; i < A; i++) initM[i] = L[i] / 2;
    const bp = solveBP(W, H, rows, cols, {
      sweeps: 10, damp: 0.6, annealFrom: 7, annealFactor: 1.06, initM, fixed: st, budget,
    });
    L = bp.L;
    if (bp.solved) return { st: Int8Array.from(bp.grid), L };
  }
  return { st, L };
}

// ---------------- per-puzzle driver ----------------

function finishWith(W, H, rows, cols, base, L, budget) {
  const st = Int8Array.from(base);
  decimate(W, H, rows, cols, st, L, budget);
  if (st.every((v) => v !== -1)) return Uint8Array.from(st);
  const sol = dfsSolve(W, H, rows, cols, st, L, budget);
  return sol ? Uint8Array.from(sol) : null;
}

function solvePuzzle(p) {
  const { W, H, rows, cols } = p;
  const A = W * H;

  let sweeps, limit;
  if (A <= 900) { sweeps = 70; limit = 60000; }
  else if (A <= 2500) { sweeps = 60; limit = 85000; }
  else { sweeps = 50; limit = 80000; }
  const budget = { count: 0, limit };
  const stageCap = (frac) => { budget.limit = Math.floor(limit * frac); };

  let base = new Int8Array(A).fill(-1);
  if (propagate(W, H, rows, cols, base, budget, null, null)) {
    if (base.every((v) => v !== -1)) return Uint8Array.from(base);
  } else {
    base = new Int8Array(A).fill(-1);
  }

  // BP run 1
  stageCap(0.10);
  const bp = solveBP(W, H, rows, cols, {
    sweeps, damp: 0.55, annealFrom: Math.floor(sweeps * 0.7), annealFactor: 1.05, initM: null, fixed: base, budget,
  });
  if (bp.solved) return bp.grid;
  const rep = repair(W, H, rows, cols, bp.grid, bp.L, 24, base, budget);
  if (rep) return rep;
  stageCap(0.24);
  const ls = localSearch(W, H, rows, cols, bp.grid, bp.L, budget, base);
  if (ls && gridValid(W, H, rows, cols, ls)) return ls;
  if (ls) {
    const rr = regionRepair(W, H, rows, cols, ls, bp.L, budget);
    if (rr) return rr;
  }
  stageCap(0.52);
  const fin = finishWith(W, H, rows, cols, base, bp.L, budget);
  if (fin) return fin;

  // BP-guided decimation from run-1 beliefs
  stageCap(0.68);
  {
    const dec = bpDecimate(W, H, rows, cols, base, bp.L, budget);
    if (dec.st.every((v) => v !== -1)) return Uint8Array.from(dec.st);
    const sol = dfsSolve(W, H, rows, cols, dec.st, dec.L, budget);
    if (sol) return Uint8Array.from(sol);
  }

  // Jittered-belief decimation retries
  stageCap(0.74);
  for (const seed of [11, 23]) {
    if (budget.count > budget.limit) break;
    const Lj = new Float64Array(A);
    for (let i = 0; i < A; i++) {
      const h = (((i + seed * 131) * 2654435761) >>> 0) / 4294967296;
      Lj[i] = bp.L[i] + (h - 0.5) * 1.6;
    }
    const finJ = finishWith(W, H, rows, cols, base, Lj, budget);
    if (finJ) return finJ;
  }

  // BP run 2 with deterministic jitter
  stageCap(0.88);
  const initM = new Float64Array(A);
  for (let i = 0; i < A; i++) {
    const h = ((i * 2654435761) >>> 0) / 4294967296;
    initM[i] = (h - 0.5) * 0.8;
  }
  const bp2 = solveBP(W, H, rows, cols, {
    sweeps, damp: 0.65, annealFrom: Math.floor(sweeps * 0.6), annealFactor: 1.08, initM, fixed: base, budget,
  });
  if (bp2.solved) return bp2.grid;
  const rep2 = repair(W, H, rows, cols, bp2.grid, bp2.L, 24, base, budget);
  if (rep2) return rep2;
  const fin2 = finishWith(W, H, rows, cols, base, bp2.L, budget);
  if (fin2) return fin2;

  // BP-guided decimation from run-2 beliefs
  stageCap(0.95);
  {
    const dec = bpDecimate(W, H, rows, cols, base, bp2.L, budget);
    if (dec.st.every((v) => v !== -1)) return Uint8Array.from(dec.st);
    const sol = dfsSolve(W, H, rows, cols, dec.st, dec.L, budget);
    if (sol) return Uint8Array.from(sol);
  }

  // BP run 3 with a different deterministic jitter
  stageCap(0.95);
  const initM3 = new Float64Array(A);
  for (let i = 0; i < A; i++) {
    const h = (((i + 977) * 2246822519) >>> 0) / 4294967296;
    initM3[i] = (h - 0.5) * 1.2;
  }
  const bp3 = solveBP(W, H, rows, cols, {
    sweeps, damp: 0.5, annealFrom: Math.floor(sweeps * 0.5), annealFactor: 1.1, initM: initM3, fixed: base, budget,
  });
  if (bp3.solved) return bp3.grid;
  const rep3 = repair(W, H, rows, cols, bp3.grid, bp3.L, 32, base, budget);
  if (rep3) return rep3;
  const fin3 = finishWith(W, H, rows, cols, base, bp3.L, budget);
  if (fin3) return fin3;

  // Long local search + region repair as the last resort
  stageCap(1.0);
  const lsLong = localSearch(W, H, rows, cols, bp3.grid, bp3.L, budget, base);
  if (lsLong && gridValid(W, H, rows, cols, lsLong)) return lsLong;
  if (lsLong) {
    const rr = regionRepair(W, H, rows, cols, lsLong, bp3.L, budget);
    if (rr) return rr;
  }
  return bp3.grid;
}

// ---------------- main ----------------

function main() {
  for (let n = 1; n <= 10; n++) {
    const id = 'i' + String(n).padStart(3, '0');
    let grid = null;
    let W = 0;
    let H = 0;
    try {
      const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
      const p = parsePuzzle(text);
      W = p.W; H = p.H;
      grid = solvePuzzle(p);
    } catch (err) {
      grid = null;
    }
    const outDir = join(OUTPUT_DIR, id);
    mkdirSync(outDir, { recursive: true });
    let out = '';
    if (grid && W > 0) {
      const lines = [];
      for (let r = 0; r < H; r++) {
        let s = '';
        for (let c = 0; c < W; c++) s += grid[r * W + c] ? '#' : '.';
        lines.push(s);
      }
      out = lines.join('\n') + '\n';
    }
    writeFileSync(join(outDir, 'solution.txt'), out);
  }
}

main();
