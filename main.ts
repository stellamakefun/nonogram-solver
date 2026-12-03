// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// One program answers all 10 instances of a set in a single run (<=60s wall).
// Method: exact DP line solving to a fixed point, full probing at the root,
// then depth-first search branching on whole lines (fewest placements first)
// with single-cell branching as a fallback. Deterministic: search limits are
// node counts, with a wall-clock safety net only to stay inside the 60s wall.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };
type Status = 'solved' | 'stuck' | 'contradiction';

// ---- exact line solving (forward/backward DP over block placements) ----
type Scratch = {
  preE: Int32Array; preF: Int32Array;
  fwd: Uint8Array; bwd: Uint8Array;
  canEmpty: Uint8Array; fillMark: Int32Array; out: Int8Array;
};
const lineCache = new Map<string, Scratch>();

function solveLine(line: Int8Array, clue: number[]): Int8Array | null {
  const L = line.length;
  const k = clue.length;
  const key = L + ',' + k;
  let sc = lineCache.get(key);
  if (!sc) {
    sc = {
      preE: new Int32Array(L + 1), preF: new Int32Array(L + 1),
      fwd: new Uint8Array((k + 1) * (L + 1)), bwd: new Uint8Array((k + 1) * (L + 2)),
      canEmpty: new Uint8Array(L), fillMark: new Int32Array(L + 1), out: new Int8Array(L),
    };
    lineCache.set(key, sc);
  }
  const { preE, preF, fwd, bwd, canEmpty, fillMark, out } = sc;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noE = (a: number, b: number): boolean => preE[b] - preE[a] === 0;
  const noF = (a: number, b: number): boolean => preF[b] - preF[a] === 0;
  const W = L + 1;
  fwd.fill(0);
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W + s - 1] === 1;
      }
      fwd[j * W + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return null;
  const W2 = L + 2;
  bwd.fill(0);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  out.fill(UNKNOWN);
  canEmpty.fill(0);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  fillMark.fill(0);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : (s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : (e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1);
      if (!right) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return null;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return out;
}

// Line solving to a fixed point, in place. Dirty row/col sets restrict the first pass.
function lineSolve(puzzle: Puzzle, grid: Int8Array, dirtyRows: Uint8Array | null = null, dirtyCols: Uint8Array | null = null): Status {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      const out = solveLine(rowBuf, rows[y]);
      if (!out) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (out[x] !== rowBuf[x]) { grid[y * W + x] = out[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      const out = solveLine(colBuf, cols[x]);
      if (!out) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (out[y] !== colBuf[y]) { grid[y * W + x] = out[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

// One trial: set cell to value, line-solve the copy (dirty only its row/col first).
function trial(puzzle: Puzzle, grid: Int8Array, cell: number, value: number): { status: Status; grid: Int8Array } {
  const { width: W, height: H } = puzzle;
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const status = lineSolve(puzzle, g, dr, dc);
  return { status, grid: g };
}

// Probing: try every unknown cell both ways; a contradicting value is ruled out.
// Mutates grid. Returns 'solved' | 'stuck' | 'contradiction'. Time-capped only.
function probe(puzzle: Puzzle, grid: Int8Array, deadline: number): Status {
  let r = lineSolve(puzzle, grid);
  if (r !== 'stuck') return r;
  for (let pass = 0; pass < 200; pass++) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (Date.now() > deadline) return 'stuck';
      const a = trial(puzzle, grid, cell, FILLED);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      const b = trial(puzzle, grid, cell, EMPTY);
      if (b.status === 'solved') { grid.set(b.grid); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') { grid.set(b.grid); moved = true; continue; }
      if (b.status === 'contradiction') { grid.set(a.grid); moved = true; continue; }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]; changed = true; }
      }
      if (changed) {
        const r2 = lineSolve(puzzle, grid);
        if (r2 !== 'stuck') return r2;
        moved = true;
      }
    }
    if (!moved) break;
  }
  return 'stuck';
}

// Number of full assignments of a line consistent with its known cells and clue,
// saturating at cap+1. O(k*L), no enumeration.
function countPlacements(line: Int8Array, clue: number[], cap = 4096): number {
  const L = line.length;
  const k = clue.length;
  const preE = new Int32Array(L + 1);
  const preF = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noE = (a: number, b: number): boolean => preE[b] - preE[a] === 0;
  const noF = (a: number, b: number): boolean => preF[b] - preF[a] === 0;
  const W = L + 1;
  const cnt = new Float64Array((k + 1) * W);
  for (let i = 0; i <= L; i++) cnt[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += cnt[j * W + i - 1];
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        if (j === 1) v += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[(j - 1) * W + s - 1];
      }
      cnt[j * W + i] = v > cap ? cap + 1 : v;
    }
  }
  return cnt[k * W + L];
}

// Enumerate all full assignments of a line consistent with its known cells and clue.
// Returns { list, capped }: list holds Int8Arrays of FILLED/EMPTY only.
function linePlacements(line: Int8Array, clue: number[], cap = 512): { list: Int8Array[]; capped: boolean } {
  const L = line.length;
  const k = clue.length;
  const cur = new Int8Array(L).fill(EMPTY);
  const out: Int8Array[] = [];
  let capped = false;
  const suffixMin = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suffixMin[j] = suffixMin[j + 1] + clue[j] + 1;
  function rec(j: number, pos: number): void {
    if (out.length >= cap) { capped = true; return; }
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    const rest = suffixMin[j + 1] > 0 ? suffixMin[j + 1] - 1 : 0;
    const last = L - len - rest;
    for (let s = pos; s <= last; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
      if (!ok) break;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (j < k - 1 && s + len < L && line[s + len] === FILLED) continue;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = EMPTY;
      if (capped) return;
    }
  }
  rec(0, 0);
  return { list: out, capped };
}

function countSettled(a: Int8Array, base: Int8Array): number {
  let n = 0;
  for (let i = 0; i < a.length; i++) if (base[i] === UNKNOWN && a[i] !== UNKNOWN) n++;
  return n;
}

// Solve one puzzle. Node cap is the primary (deterministic) limit;
// deadlineMs is a wall-clock safety net only.
function solvePuzzle(puzzle: Puzzle, deadlineMs: number, nodeCap: number): Int8Array | null {
  const { width: W, height: H } = puzzle;
  const start = Date.now();
  const deadline = start + deadlineMs;
  let nodes = 0;
  const grid0 = new Int8Array(W * H);
  const probeDeadline = Math.min(deadline, start + Math.max(500, deadlineMs / 4));
  const pstatus = probe(puzzle, grid0, probeDeadline);
  if (pstatus === 'solved') return grid0;
  if (pstatus === 'contradiction') return null;

  type Branch =
    | { kind: 'dead' }
    | { kind: 'line'; isRow: boolean; idx: number; pls: Int8Array[] }
    | { kind: 'cell'; cell: number };

  function pickBranch(grid: Int8Array): Branch | null {
    const cands: { isRow: boolean; idx: number; unk: number; first: number }[] = [];
    for (let y = 0; y < H; y++) {
      let unk = 0;
      let first = -1;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { unk++; if (first < 0) first = y * W + x; }
      if (unk > 0) cands.push({ isRow: true, idx: y, unk, first });
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      let first = -1;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { unk++; if (first < 0) first = y * W + x; }
      if (unk > 0) cands.push({ isRow: false, idx: x, unk, first });
    }
    if (cands.length === 0) return null;
    cands.sort((a, b) => a.unk - b.unk);
    const top = cands.slice(0, 10);
    const lineBuf = new Int8Array(Math.max(W, H));
    let bestLine: { isRow: boolean; idx: number; n: number; buf: Int8Array; clue: number[] } | null = null;
    for (const c of top) {
      const clue = c.isRow ? puzzle.rows[c.idx] : puzzle.cols[c.idx];
      const L = c.isRow ? W : H;
      for (let i = 0; i < L; i++) lineBuf[i] = c.isRow ? grid[c.idx * W + i] : grid[i * W + c.idx];
      const n = countPlacements(lineBuf.subarray(0, L), clue, 256);
      if (n === 0) return { kind: 'dead' };
      if (n === 1) {
        const { list } = linePlacements(lineBuf.subarray(0, L), clue, 2);
        return { kind: 'line', isRow: c.isRow, idx: c.idx, pls: list };
      }
      if (n <= 256 && (!bestLine || n < bestLine.n)) bestLine = { kind: 'line', isRow: c.isRow, idx: c.idx, n, buf: lineBuf.slice(0, L), clue };
    }
    if (bestLine) {
      const { list } = linePlacements(bestLine.buf, bestLine.clue, 257);
      return { kind: 'line', isRow: bestLine.isRow, idx: bestLine.idx, pls: list };
    }
    return { kind: 'cell', cell: cands[0].first };
  }

  function dfs(grid: Int8Array, depth: number): Int8Array | null {
    nodes++;
    if (nodes >= nodeCap) return null;
    if ((nodes & 63) === 0 && Date.now() > deadline) return null;
    const r = lineSolve(puzzle, grid);
    if (r === 'solved') return grid;
    if (r === 'contradiction') return null;
    if (Date.now() > deadline) return null;
    if (depth === 0) {
      const ps = probe(puzzle, grid, Math.min(deadline, Date.now() + 400));
      if (ps === 'solved') return grid;
      if (ps === 'contradiction') return null;
      const r2 = lineSolve(puzzle, grid);
      if (r2 === 'solved') return grid;
      if (r2 === 'contradiction') return null;
    }
    const br = pickBranch(grid);
    if (!br) return null;
    if (br.kind === 'dead') return null;
    if (br.kind === 'line') {
      for (const pl of br.pls) {
        if (Date.now() > deadline) return null;
        const g = grid.slice();
        if (br.isRow) for (let x = 0; x < W; x++) g[br.idx * W + x] = pl[x];
        else for (let y = 0; y < H; y++) g[y * W + br.idx] = pl[y];
        const s = dfs(g, depth + 1);
        if (s) return s;
      }
      return null;
    }
    const a = trial(puzzle, grid, br.cell, FILLED);
    const b = trial(puzzle, grid, br.cell, EMPTY);
    if (a.status === 'solved') return a.grid;
    if (b.status === 'solved') return b.grid;
    if (a.status === 'contradiction' && b.status === 'contradiction') return null;
    const order: Int8Array[] = [];
    if (a.status === 'contradiction') order.push(b.grid);
    else if (b.status === 'contradiction') order.push(a.grid);
    else {
      const ca = countSettled(a.grid, grid);
      const cb = countSettled(b.grid, grid);
      if (ca >= cb) order.push(a.grid, b.grid); else order.push(b.grid, a.grid);
    }
    for (const g of order) {
      if (Date.now() > deadline) return null;
      const s = dfs(g, depth + 1);
      if (s) return s;
    }
    return null;
  }
  return dfs(grid0, 0);
}

// ---- driver ----
function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width, height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function gridText(puzzle: Puzzle, grid: Int8Array | null): string {
  const rows: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let line = '';
    for (let x = 0; x < puzzle.width; x++) line += grid && grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    rows.push(line);
  }
  return rows.join('\n') + '\n';
}

const START = Date.now();
const GLOBAL_DEADLINE = START + 54000; // safety net: stay inside the 60s wall
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
// Solve smallest first so the easy points are banked early; write a valid
// (all-empty) answer for each instance up front so a late kill still leaves
// well-formed outputs behind.
const jobs = ids.map((id) => {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, null));
  return { id, puzzle, area: puzzle.width * puzzle.height };
});
jobs.sort((a, b) => a.area - b.area);

for (let k = 0; k < jobs.length; k++) {
  const { id, puzzle, area } = jobs[k];
  const left = jobs.length - k;
  const remainMs = GLOBAL_DEADLINE - Date.now();
  if (remainMs <= 0) break;
  // Small/medium puzzles solve in a handful of nodes; big ones get a bounded
  // share of what is left. Node caps keep the work deterministic.
  const nodeCap = area <= 2500 ? 20000 : 1800;
  const budgetMs = Math.min(remainMs - 500 * (left - 1), area <= 2500 ? 8000 : 12000);
  const sol = solvePuzzle(puzzle, Math.max(500, budgetMs), nodeCap);
  if (sol) writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, sol));
}
