// Nonogram solver — exact, deterministic, no clock/env/network use.
// Strategy: DP line solver (forward/backward placement feasibility) to a
// fixpoint over rows/columns, then depth-first search branching on a cell of
// the most constrained unfinished line (fewest unknown cells, ties broken by
// fewest remaining placements counted by DP). All budgets are counted in
// deterministic work units (line solves and search nodes), never wall time,
// so two runs produce identical output. Every instance is always answered in
// the required format: on search exhaustion or any unexpected failure the
// fallback is an all-'.' grid.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budgets (counted, never time-based). The per-puzzle
// cap gives every instance a fair share: an instance that cannot be solved
// within it falls back to an all-empty grid instead of starving the rest.
const MAX_LINE_SOLVES_TOTAL = 700000; // across the whole set
const MAX_LINE_SOLVES_PER_PUZZLE = 150000;
const MAX_NODES_PER_PUZZLE = 200000;

let lineSolves = 0;
let lineSolveCap = MAX_LINE_SOLVES_TOTAL;
let cellsSetTotal = 0; // cells fixed by propagate(), counted for trial impact
const DEBUG = process.env.MAKEFUN_DEBUG === '1';

// ---- scratch buffers (single-threaded, solveLine is never re-entered) ----
const MAX_L = 256;
const MAX_K = 256;
const fwd = new Uint8Array((MAX_K + 1) * (MAX_L + 1));
const bwd = new Uint8Array((MAX_K + 1) * (MAX_L + 2));
const emptyBefore = new Int32Array(MAX_L + 1);
const filledBefore = new Int32Array(MAX_L + 1);
const canEmpty = new Uint8Array(MAX_L);
const fillMark = new Int32Array(MAX_L + 1);
const dpCount = new Float64Array((MAX_K + 1) * (MAX_L + 1));
const rowBuf = new Int8Array(MAX_L);
const rowOut = new Int8Array(MAX_L);
const colBuf = new Int8Array(MAX_L);
const colOut = new Int8Array(MAX_L);

/**
 * Solve one line exactly: `line` holds UNKNOWN/FILLED/EMPTY per cell, `clue`
 * the block lengths. Writes the forced value of every cell into `out`
 * (UNKNOWN where both values remain possible). Returns false on contradiction.
 */
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;

  const W1 = L + 1;
  // fwd[j*W1+i]: blocks 0..j-1 fit in [0, i). Boundary: fwd[j][0] = (j===0).
  for (let j = 0; j <= k; j++) fwd[j * W1] = j === 0 ? 1 : 0;
  for (let i = 1; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  const W2 = L + 2;
  // bwd[j*W2+i]: blocks j..k-1 fit in [i, L). Boundary: bwd[j][L] = (j===k).
  for (let j = 0; j <= k; j++) bwd[j * W2 + L] = j === k ? 1 : 0;
  for (let i = 0; i < L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/** Number of placements of `clue` consistent with `line`, capped at `cap`. */
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  for (let j = 0; j <= k; j++) dpCount[j * W1] = j === 0 ? 1 : 0;
  for (let i = 1; i <= L; i++) dpCount[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let n = line[i - 1] !== FILLED ? dpCount[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        let add = 0;
        if (j === 1) add = dpCount[s];
        else if (s >= 1 && line[s - 1] !== FILLED) add = dpCount[prev + s - 1];
        n += add;
        if (n > cap) n = cap;
      }
      dpCount[base + i] = n;
    }
  }
  return dpCount[k * W1 + L];
}

/**
 * Line solving to a fixpoint on `grid` (changed in place). Only lines flagged
 * in `dirtyRows`/`dirtyCols` are (re)examined. Returns 'solved' | 'stuck' |
 * 'contradiction' | 'budget' (global line-solve budget spent).
 */
function propagate(puzzle, grid, dirtyRows, dirtyCols) {
  const W = puzzle.width;
  const H = puzzle.height;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!dirtyRows[y]) continue;
      dirtyRows[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++lineSolves > lineSolveCap) return 'budget';
      if (!solveLine(rowBuf.subarray(0, W), puzzle.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          cellsSetTotal++;
          dirtyCols[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!dirtyCols[x]) continue;
      dirtyCols[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++lineSolves > lineSolveCap) return 'budget';
      if (!solveLine(colBuf.subarray(0, H), puzzle.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          cellsSetTotal++;
          dirtyRows[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 'stuck';
  }
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (!same(lineClueOf(line.subarray(0, W)), puzzle.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (!same(lineClueOf(line.subarray(0, H)), puzzle.cols[x])) return false;
  }
  return true;
}

/**
 * The branch cell: first unknown cell of the most constrained unfinished
 * line — fewest unknown cells, ties broken by fewest remaining placements
 * (DP-counted, capped), then rows before columns, then lowest index.
 */
function branchCell(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  // Pass 1: fewest unknown cells among unfinished lines.
  let minUnknown = Infinity;
  const cands = []; // [isRow, index, firstCell]
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n === 0) continue;
    if (n < minUnknown) {
      minUnknown = n;
      cands.length = 0;
      cands.push([1, y, first]);
    } else if (n === minUnknown) {
      cands.push([1, y, first]);
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n === 0) continue;
    if (n < minUnknown) {
      minUnknown = n;
      cands.length = 0;
      cands.push([0, x, first]);
    } else if (n === minUnknown) {
      cands.push([0, x, first]);
    }
  }
  if (cands.length === 0) return -1;
  if (cands.length === 1) return cands[0][2];
  // Pass 2: among the tied lines, fewest placements wins.
  let bestCell = cands[0][2];
  let bestCount = Infinity;
  for (const [isRow, idx] of cands) {
    let c;
    if (isRow) {
      for (let x = 0; x < W; x++) rowBuf[x] = grid[idx * W + x];
      c = countPlacements(rowBuf.subarray(0, W), puzzle.rows[idx], bestCount);
    } else {
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + idx];
      c = countPlacements(colBuf.subarray(0, H), puzzle.cols[idx], bestCount);
    }
    if (c < bestCount) {
      bestCount = c;
      bestCell = cands.find((cc) => cc[0] === isRow && cc[1] === idx)[2];
    }
  }
  return bestCell;
}

/** Trial: set one cell on a copy and propagate from its row/column. */
function trial(puzzle, grid, cell, value) {
  const W = puzzle.width;
  const H = puzzle.height;
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const before = cellsSetTotal;
  const status = propagate(puzzle, g, dr, dc);
  return { grid: g, status, fixed: cellsSetTotal - before };
}

// Impact of each cell's two trials during the last probe pass, for branch
// choice: impact[cell] = cells fixed by the weaker of its two trials.
let impact = new Int32Array(0);
let impactValue = new Int8Array(0); // value whose trial fixed more, per cell

/**
 * Probing on `grid` (changed in place): propagate to a fixpoint, then try
 * every unknown cell both ways; a value that contradicts is ruled out, the
 * cells both trials agree on are set. At most PROBE_PASSES passes per call:
 * one pass captures most of the value, and the search's child nodes keep
 * probing, so capping here interleaves probing with branching instead of
 * burning the whole budget at one node. Returns 'solved' (grid holds the
 * solution) | 'stuck' | 'contradiction' | 'budget'.
 */
const PROBE_PASSES = 1;
function probe(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  impact = new Int32Array(W * H);
  impactValue = new Int8Array(W * H);
  for (let pass = 0, moved = true; pass < PROBE_PASSES && moved; pass++) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puzzle, grid, cell, FILLED);
      if (a.status === 'budget') return 'budget';
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(puzzle, grid, cell, EMPTY);
      if (b.status === 'budget') return 'budget';
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return 'contradiction';
      }
      // Record impact for branch choice: cells fixed by the weaker trial.
      impact[cell] = a.fixed < b.fixed ? a.fixed : b.fixed;
      impactValue[cell] = a.fixed >= b.fixed ? FILLED : EMPTY;
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            dr[(i / W) | 0] = 1;
            dc[i % W] = 1;
            changed = true;
          }
        }
        if (changed) {
          const st = propagate(puzzle, grid, dr, dc);
          if (st === 'budget') return 'budget';
          if (st === 'solved') return 'solved';
          if (st === 'contradiction') return 'contradiction';
        }
      }
      if (changed) moved = true;
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 'stuck';
  }
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

/** Depth-first search for one solution. Returns a solved grid or null. */
function search(puzzle, startGrid) {
  const W = puzzle.width;
  const H = puzzle.height;
  let nodes = 0;
  let outOfBudget = false;

  const visit = (grid, dirtyRows, dirtyCols) => {
    if (outOfBudget) return null;
    if (++nodes > MAX_NODES_PER_PUZZLE) {
      outOfBudget = true;
      return null;
    }
    // Settle the node: propagate, then probe.
    const st0 = propagate(puzzle, grid, dirtyRows, dirtyCols);
    if (st0 === 'solved') return grid;
    if (st0 === 'budget') {
      outOfBudget = true;
      return null;
    }
    if (st0 === 'contradiction') return null;
    const st = probe(puzzle, grid);
    if (st === 'solved') return grid;
    if (st === 'budget') {
      outOfBudget = true;
      return null;
    }
    if (st === 'contradiction') return null;
    // Branch: unknown cell with the greatest probe impact (ties: first in
    // row-major order); value order: the trial that fixed more first.
    // When probing fixed nothing anywhere, fall back to the most
    // constrained line instead of an arbitrary first cell.
    let cell = -1;
    let bestImpact = -1;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN && impact[i] > bestImpact) {
        bestImpact = impact[i];
        cell = i;
      }
    }
    if (bestImpact <= 0) cell = branchCell(puzzle, grid);
    if (cell < 0) cell = branchCell(puzzle, grid);
    if (cell < 0) return null;
    const first = impactValue[cell] === EMPTY ? EMPTY : FILLED;
    const second = first === FILLED ? EMPTY : FILLED;
    for (const v of [first, second]) {
      const g = grid.slice();
      g[cell] = v;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[(cell / W) | 0] = 1;
      dc[cell % W] = 1;
      const found = visit(g, dr, dc);
      if (found) return found;
      if (outOfBudget) return null;
    }
    return null;
  };

  const dr = new Uint8Array(H).fill(1);
  const dc = new Uint8Array(W).fill(1);
  const found = visit(startGrid, dr, dc);
  if (DEBUG) console.error(`search nodes=${nodes} outOfBudget=${outOfBudget} lineSolves=${lineSolves}`);
  return found;
}

function solvePuzzle(puzzle) {
  lineSolveCap = Math.min(lineSolves + MAX_LINE_SOLVES_PER_PUZZLE, MAX_LINE_SOLVES_TOTAL);
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const dr = new Uint8Array(puzzle.height).fill(1);
  const dc = new Uint8Array(puzzle.width).fill(1);
  const status = propagate(puzzle, grid, dr, dc);
  if (status === 'solved') return grid;
  if (status === 'stuck') {
    const found = search(puzzle, grid);
    if (found && verify(puzzle, found)) return found;
  }
  // Contradiction, budget spent, or search exhausted: fall back to a
  // correctly-formatted all-empty grid (answered, 0 points).
  return null;
}

function readPuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => {
    const t = (l ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function gridText(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  const out = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    out.push(s);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  let puzzle;
  try {
    puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  } catch {
    continue;
  }
  let solved = null;
  try {
    solved = solvePuzzle(puzzle);
  } catch {
    solved = null;
  }
  const grid = solved ?? new Int8Array(puzzle.width * puzzle.height);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
if (DEBUG) console.error(`total lineSolves=${lineSolves}`);
