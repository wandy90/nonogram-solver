// Nonogram solver — exact, deterministic, no clock/env/network use.
// Strategy: DP line solver (forward/backward placement feasibility) to a
// fixpoint over rows/columns, probing (tentatively set each unknown cell,
// propagate, keep the deductions both trials agree on and rule out values
// that contradict), and depth-first search branching on the cell whose
// trials fixed the most. The search runs as a ladder of attempts: the first
// is the plain deterministic search with uncapped probing; later attempts
// cap the probing trials per node (most-constrained cells first) and
// re-roll branch tie-breaks and value order with a fixed-seed PRNG, so a
// hard instance gets several independent draws from the runtime
// distribution instead of one unlucky path. All budgets are counted in
// deterministic work units (line solves and search nodes), never wall time,
// so two runs produce identical output. Every instance is always answered
// in the required format: on search exhaustion or any unexpected failure
// the fallback is an all-'.' grid.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budgets (counted, never time-based). A global cap
// bounds the whole set; per-puzzle caps sized by area keep one hopeless
// instance from starving the rest, while still giving a large instance
// enough work for the uncapped-probing attempt that cracks the tractable
// ones. An instance that cannot be solved within its cap falls back to an
// all-empty grid (answered, 0 points).
const MAX_LINE_SOLVES_TOTAL = 800000; // across the whole set
const MAX_LINE_SOLVES_SMALL = 100000; // area <= BIG_AREA
const MAX_LINE_SOLVES_BIG = 320000; // area > BIG_AREA
const BIG_AREA = 2500;
// Search attempts per puzzle: attempt 0 is deterministic with uncapped
// probing; later attempts use capped probing and PRNG tie-breaking.
// `nodes` caps the DFS nodes of the attempt; the line-solve caps above
// usually bind first on large puzzles.
const ATTEMPTS = [
  { nodes: 30, trialCap: Infinity },
  { nodes: 60, trialCap: 700 },
  { nodes: 120, trialCap: 700 },
  { nodes: 240, trialCap: 700 },
];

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
 * Probing on `grid` (changed in place): try unknown cells both ways; a
 * value that contradicts is ruled out, the cells both trials agree on are
 * set. Cells are tried in order of (unknowns in their row + unknowns in
 * their column) ascending — the most constrained region first — and the
 * pass stops once `trialCap` trials have run (one trial = one cell set to
 * one value); every deduction made along the way is sound regardless of
 * the cap. One pass per call: the search's child nodes probe again, so
 * capping here interleaves probing with branching instead of burning the
 * whole budget at one node. Returns 'solved' (grid holds the solution) |
 * 'stuck' | 'contradiction' | 'budget'.
 */
function probe(puzzle, grid, trialCap) {
  const W = puzzle.width;
  const H = puzzle.height;
  impact = new Int32Array(W * H);
  impactValue = new Int8Array(W * H);
  // Order cells by constraint density: fewest unknowns in row+column first.
  const rowUnk = new Int32Array(H);
  const colUnk = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        rowUnk[y]++;
        colUnk[x]++;
      }
    }
  }
  const cells = [];
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
  cells.sort((a, b) => {
    const sa = rowUnk[(a / W) | 0] + colUnk[a % W];
    const sb = rowUnk[(b / W) | 0] + colUnk[b % W];
    return sa - sb || a - b;
  });
  let trials = 0;
  for (const cell of cells) {
    if (grid[cell] !== UNKNOWN) continue;
    if (trials >= trialCap) break;
    trials++;
    const a = trial(puzzle, grid, cell, FILLED);
    if (a.status === 'budget') return 'budget';
    if (a.status === 'solved') {
      grid.set(a.grid);
      return 'solved';
    }
    trials++;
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
    if (a.status === 'contradiction') {
      grid.set(b.grid);
    } else if (b.status === 'contradiction') {
      grid.set(a.grid);
    } else {
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      let changed = false;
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
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 'stuck';
  }
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

/** Fixed-seed PRNG (mulberry32) — deterministic across runs and machines. */
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t = (t + Math.imul(t ^ (t >>> 7), t | 61)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * One depth-first search attempt. `rnd` is null for the deterministic
 * attempt; otherwise branch ties among max-impact cells are picked with
 * the PRNG and the value order is flipped with probability 0.35, making
 * attempts independent draws. Returns { found, nodes, outOfBudget }.
 */
function searchAttempt(puzzle, startGrid, nodeCap, trialCap, rnd) {
  const W = puzzle.width;
  const H = puzzle.height;
  let nodes = 0;
  let outOfBudget = false;

  const visit = (grid, dirtyRows, dirtyCols) => {
    if (outOfBudget) return null;
    if (++nodes > nodeCap) {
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
    const st = probe(puzzle, grid, trialCap);
    if (st === 'solved') return grid;
    if (st === 'budget') {
      outOfBudget = true;
      return null;
    }
    if (st === 'contradiction') return null;
    // Branch: unknown cell with the greatest probe impact; value order:
    // the trial that fixed more first. When probing fixed nothing
    // anywhere, fall back to the most constrained line's first cell.
    let bestImpact = -1;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN && impact[i] > bestImpact) bestImpact = impact[i];
    }
    let cell = -1;
    if (bestImpact > 0) {
      if (rnd) {
        const ties = [];
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && impact[i] === bestImpact) ties.push(i);
        }
        cell = ties[(rnd() * ties.length) | 0];
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && impact[i] === bestImpact) {
            cell = i;
            break;
          }
        }
      }
    }
    if (cell < 0) cell = branchCell(puzzle, grid);
    if (cell < 0) return null;
    let first = impactValue[cell] === EMPTY ? EMPTY : FILLED;
    if (rnd && rnd() < 0.35) first = first === FILLED ? EMPTY : FILLED;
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
  return { found, nodes, outOfBudget };
}

function solvePuzzle(puzzle) {
  const area = puzzle.width * puzzle.height;
  const perPuzzle = area > BIG_AREA ? MAX_LINE_SOLVES_BIG : MAX_LINE_SOLVES_SMALL;
  lineSolveCap = Math.min(lineSolves + perPuzzle, MAX_LINE_SOLVES_TOTAL);
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const dr = new Uint8Array(puzzle.height).fill(1);
  const dc = new Uint8Array(puzzle.width).fill(1);
  const status = propagate(puzzle, grid, dr, dc);
  if (status === 'solved') return grid;
  if (status === 'stuck') {
    for (let attempt = 0; attempt < ATTEMPTS.length; attempt++) {
      const { nodes: nodeCap, trialCap } = ATTEMPTS[attempt];
      const rnd = attempt === 0 ? null : mulberry32(0x9e3779b9 ^ (attempt * 2654435761));
      const r = searchAttempt(puzzle, grid.slice(), nodeCap, trialCap, rnd);
      if (DEBUG) {
        console.error(`attempt ${attempt} nodes=${r.nodes} found=${!!r.found} lineSolves=${lineSolves}`);
      }
      if (r.found && verify(puzzle, r.found)) return r.found;
      if (lineSolves >= lineSolveCap) break;
    }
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
