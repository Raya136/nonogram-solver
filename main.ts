// Nonogram solver for make.fun bounty nonogram-solver-01-run-20261202.
// Approach: per-line dynamic programming (all placements consistent with known
// cells), constraint propagation across rows/columns until fixpoint, probing
// (test both values of a cell; a contradicting value forces the other), then
// depth-first search branching on the most constrained cell (minimum
// rowUnknowns * colUnknowns), children ordered by fewest unknowns left.
// Deterministic: search is budgeted by work count (line solves), never by
// the clock, and there is no randomness anywhere.
// Node 22 standard library only; no network.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell states.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').filter((l) => l.trim().length > 0);
  const [width, height] = lines[0]!.split(/\s+/).map(Number);
  const clue = (s: string): number[] => s.split(/\s+/).map(Number).filter((n) => n > 0);
  const rowClues: number[][] = [];
  for (let r = 0; r < height!; r++) rowClues.push(clue(lines[1 + r] ?? ''));
  const colClues: number[][] = [];
  for (let c = 0; c < width!; c++) colClues.push(clue(lines[1 + height! + c] ?? ''));
  return { width: width!, height: height!, rowClues, colClues };
}

// Scratch buffers reused by solveLine (sized for the largest line seen).
const MAX_LINE = 512;
const MAX_BLOCKS = 256;
const emptyPre = new Int32Array(MAX_LINE + 1);
const pref = new Uint8Array((MAX_BLOCKS + 1) * (MAX_LINE + 1));
const suff = new Uint8Array((MAX_BLOCKS + 1) * (MAX_LINE + 1));
const canFill = new Uint8Array(MAX_LINE);
const canEmpty = new Uint8Array(MAX_LINE);

/**
 * Solve one line: given its length, clue blocks and current cell states
 * (cells[off .. off+len)), return the cells forced in every consistent
 * placement, or null if no placement is consistent. Forward/backward DP.
 */
function solveLine(len: number, blocks: number[], cells: Uint8Array, off: number): Uint8Array | null {
  const nb = blocks.length;
  for (let i = 0; i < len; i++) {
    emptyPre[i + 1] = emptyPre[i]! + (cells[off + i] === EMPTY ? 1 : 0);
    canFill[i] = 0;
    canEmpty[i] = 0;
  }
  const noEmpty = (a: number, b: number) => emptyPre[b]! - emptyPre[a]! === 0; // [a,b)

  const W = MAX_LINE + 1;
  // Clear the used region of the scratch DP tables (stale values from a
  // previous call must not leak in; pref[b][0] and suff[b][len] are read).
  for (let b = 0; b <= nb; b++) {
    pref.fill(0, b * W, b * W + len + 1);
    suff.fill(0, b * W, b * W + len + 1);
  }
  // pref[b][i]: first b blocks placeable within [0,i).
  pref[0] = 1;
  for (let i = 1; i <= len; i++) pref[i] = pref[i - 1]! && cells[off + i - 1] !== FILLED ? 1 : 0;
  for (let b = 1; b <= nb; b++) {
    const bl = blocks[b - 1]!;
    const row = b * W;
    const prow = (b - 1) * W;
    for (let i = 1; i <= len; i++) {
      let ok = pref[row + i - 1]! && cells[off + i - 1] !== FILLED;
      if (!ok && i >= bl && noEmpty(i - bl, i)) {
        const s = i - bl;
        ok = s === 0 ? pref[prow]! === 1 : cells[off + s - 1] !== FILLED && pref[prow + s - 1]! === 1;
      }
      pref[row + i] = ok ? 1 : 0;
    }
  }
  // suff[b][i]: blocks b.. placeable within [i,len).
  suff[nb * W + len] = 1;
  for (let i = len - 1; i >= 0; i--) suff[nb * W + i] = suff[nb * W + i + 1]! && cells[off + i] !== FILLED ? 1 : 0;
  for (let b = nb - 1; b >= 0; b--) {
    const bl = blocks[b]!;
    const row = b * W;
    const nrow = (b + 1) * W;
    for (let i = len - 1; i >= 0; i--) {
      let ok = suff[row + i + 1]! && cells[off + i] !== FILLED;
      if (!ok && i + bl <= len && noEmpty(i, i + bl)) {
        const e = i + bl;
        ok = e === len ? suff[nrow + len]! === 1 : cells[off + e] !== FILLED && suff[nrow + e + 1]! === 1;
      }
      suff[row + i] = ok ? 1 : 0;
    }
  }
  if (!pref[nb * W + len]) return null;

  // Cell i can be filled iff some block placement covering i lies on a full path.
  for (let b = 0; b < nb; b++) {
    const bl = blocks[b]!;
    const row = b * W;
    const nrow = (b + 1) * W;
    for (let s = 0; s + bl <= len; s++) {
      if (!noEmpty(s, s + bl)) continue;
      const left = s === 0 ? pref[row]! === 1 : cells[off + s - 1] !== FILLED && pref[row + s - 1]! === 1;
      if (!left) continue;
      const e = s + bl;
      const right = e === len ? suff[nrow + len]! === 1 : cells[off + e] !== FILLED && suff[nrow + e + 1]! === 1;
      if (!right) continue;
      for (let i = s; i < e; i++) canFill[i] = 1;
    }
  }
  // Cell i can be empty iff some block split leaves i in a gap.
  for (let i = 0; i < len; i++) {
    if (cells[off + i] === FILLED) continue;
    for (let b = 0; b <= nb; b++) {
      if (pref[b * W + i] && suff[b * W + i + 1]) { canEmpty[i] = 1; break; }
    }
  }

  const out = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    if (canFill[i] && !canEmpty[i]) out[i] = FILLED;
    else if (canEmpty[i] && !canFill[i]) out[i] = EMPTY;
    else if (!canFill[i] && !canEmpty[i]) return null;
    else out[i] = cells[off + i]!;
  }
  return out;
}

// Cache of solved lines: key = clue + cell states. Line solving dominates
// runtime, and search revisits the same line states many times.
const lineCache = new Map<string, Uint8Array | null>();
// Work counter (line-solve calls) used for deterministic budgets.
let work = 0;

function solveLineCached(len: number, blocks: number[], cells: Uint8Array, off: number): Uint8Array | null {
  work++;
  let key = blocks.join(',') + '|';
  for (let i = 0; i < len; i++) key += cells[off + i];
  const hit = lineCache.get(key);
  if (hit !== undefined) return hit;
  const solved = solveLine(len, blocks, cells, off);
  if (lineCache.size < 400000) lineCache.set(key, solved);
  return solved;
}

/** Propagate line constraints to a fixpoint. Returns false on contradiction. */
function propagate(p: Puzzle, grid: Uint8Array, dirtyRows: Set<number>, dirtyCols: Set<number>): boolean {
  const { width: W, height: H } = p;
  const line = new Uint8Array(Math.max(W, H));
  while (dirtyRows.size || dirtyCols.size) {
    while (dirtyRows.size) {
      const r = dirtyRows.values().next().value as number;
      dirtyRows.delete(r);
      for (let c = 0; c < W; c++) line[c] = grid[r * W + c]!;
      const solved = solveLineCached(W, p.rowClues[r]!, line, 0);
      if (!solved) return false;
      for (let c = 0; c < W; c++) {
        const v = solved[c]!;
        if (v !== UNKNOWN && grid[r * W + c] === UNKNOWN) {
          grid[r * W + c] = v;
          dirtyCols.add(c);
        }
      }
    }
    while (dirtyCols.size) {
      const c = dirtyCols.values().next().value as number;
      dirtyCols.delete(c);
      for (let r = 0; r < H; r++) line[r] = grid[r * W + c]!;
      const solved = solveLineCached(H, p.colClues[c]!, line, 0);
      if (!solved) return false;
      for (let r = 0; r < H; r++) {
        const v = solved[r]!;
        if (v !== UNKNOWN && grid[r * W + c] === UNKNOWN) {
          grid[r * W + c] = v;
          dirtyRows.add(r);
        }
      }
    }
  }
  return true;
}

function allRowsCols(p: Puzzle): { rows: Set<number>; cols: Set<number> } {
  return {
    rows: new Set(Array.from({ length: p.height }, (_, i) => i)),
    cols: new Set(Array.from({ length: p.width }, (_, i) => i)),
  };
}

function unkCount(grid: Uint8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

function isComplete(grid: Uint8Array): boolean {
  return unkCount(grid) === 0;
}

/** Pick the unknown cell minimizing rowUnknowns * colUnknowns. */
function pickCell(p: Puzzle, grid: Uint8Array): number {
  const { width: W, height: H } = p;
  const rowUnk = new Int32Array(H);
  const colUnk = new Int32Array(W);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) if (grid[r * W + c] === UNKNOWN) { rowUnk[r]++; colUnk[c]++; }
  let best = -1;
  let bestScore = Infinity;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const sc = rowUnk[Math.floor(i / W)]! * colUnk[i % W]!;
    if (sc < bestScore) { bestScore = sc; best = i; }
  }
  return best;
}

interface Budget { limit: number }

function search(p: Puzzle, grid: Uint8Array, budget: Budget): Uint8Array | null {
  if (isComplete(grid)) return grid;
  if (work >= budget.limit) return null;
  const idx = pickCell(p, grid);
  if (idx < 0) return grid;
  const r = Math.floor(idx / p.width);
  const c = idx % p.width;
  // Evaluate both children first; try the one leaving fewer unknowns first.
  const children: { g: Uint8Array; unk: number }[] = [];
  for (const value of [FILLED, EMPTY]) {
    const copy = new Uint8Array(grid);
    copy[idx] = value;
    if (propagate(p, copy, new Set([r]), new Set([c]))) children.push({ g: copy, unk: unkCount(copy) });
  }
  children.sort((x, y) => x.unk - y.unk);
  for (const ch of children) {
    const found = search(p, ch.g, budget);
    if (found) return found;
    if (work >= budget.limit) return null;
  }
  return null;
}

/**
 * Probing: for each unknown cell (most constrained lines first), test both
 * values with propagation; if one contradicts, the other is forced. Bounded
 * by the shared work budget so runtime stays deterministic.
 */
function probe(p: Puzzle, grid: Uint8Array, budget: Budget): boolean {
  const { width: W, height: H } = p;
  let progress = true;
  while (progress && work < budget.limit) {
    progress = false;
    const rowUnk = new Int32Array(H);
    const colUnk = new Int32Array(W);
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) if (grid[r * W + c] === UNKNOWN) { rowUnk[r]++; colUnk[c]++; }
    const cells: number[] = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
    cells.sort((a, b) => {
      const sa = Math.min(rowUnk[Math.floor(a / W)]!, colUnk[a % W]!);
      const sb = Math.min(rowUnk[Math.floor(b / W)]!, colUnk[b % W]!);
      return sa - sb || a - b;
    });
    for (const idx of cells) {
      if (work >= budget.limit) break;
      if (grid[idx] !== UNKNOWN) continue;
      const r = Math.floor(idx / W);
      const c = idx % W;
      const outcomes: boolean[] = [];
      for (const value of [FILLED, EMPTY]) {
        const copy = new Uint8Array(grid);
        copy[idx] = value;
        outcomes.push(propagate(p, copy, new Set([r]), new Set([c])));
      }
      if (!outcomes[0] && !outcomes[1]) return false;
      if (!outcomes[0] || !outcomes[1]) {
        grid[idx] = outcomes[0] ? FILLED : EMPTY;
        if (!propagate(p, grid, new Set([r]), new Set([c]))) return false;
        progress = true;
      }
    }
  }
  return true;
}

function solvePuzzle(p: Puzzle, workLimit: number): Uint8Array {
  const grid = new Uint8Array(p.width * p.height);
  const { rows, cols } = allRowsCols(p);
  const budget: Budget = { limit: work + workLimit };
  if (propagate(p, grid, rows, cols)) {
    const probeOk = isComplete(grid) || probe(p, grid, budget);
    if (probeOk && isComplete(grid)) return grid;
    if (probeOk) {
      const found = search(p, grid, budget);
      if (found) return found;
    }
  }
  // Fallback: fill remaining unknowns with EMPTY so output format stays valid.
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return grid;
}

function main(): void {
  const ids = readdirSync(INPUT_DIR).sort();
  // Deterministic work budget (line solves) per puzzle, scaled by area.
  // Sized from practice-set measurements so the whole set stays near a
  // third of the 60 s sandbox wall even if every puzzle burns its full
  // budget: small puzzles solve in <1k work, the 40-50 tier in ~57k,
  // and the 60-70 tier does not solve even at 500k, so it gets only a
  // token budget instead of burning the wall.
  for (const id of ids) {
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const puzzle = parsePuzzle(text);
    const area = puzzle.width * puzzle.height;
    const workLimit = area <= 900 ? 60000 : area <= 2500 ? 150000 : 40000;
    const grid = solvePuzzle(puzzle, workLimit);
    const rows: string[] = [];
    for (let r = 0; r < puzzle.height; r++) {
      let s = '';
      for (let c = 0; c < puzzle.width; c++) s += grid[r * puzzle.width + c] === FILLED ? '#' : '.';
      rows.push(s);
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

main();
