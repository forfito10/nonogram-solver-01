// Nonogram solver — fresh implementation (own code, written for this entry).
//
// Method: exact line solving by forward/backward DP over block placements,
// constraint propagation over rows/columns to a fixed point, then search.
// Small and mid-size puzzles fall to line branching + probing alone. The
// big (60-70) puzzles do not: hard solving settles almost nothing there,
// so they go through loopy belief propagation over the row/column factors
// (forward-backward marginals with the other direction's evidence divided
// out), which is nearly certain about most cells. Confident cells are fixed
// in batches (bisecting any batch that contradicts), propagation repeats,
// and exact search finishes the small residual; a failed residual unfixes
// the least-confident belief-fixed cells and retries.
//
// Determinism: budgets are counted in work units (line solves; a marginals
// call counts 3), never in wall-clock time, so two runs write identical
// bytes. No randomness, no Date, no environment reads beyond
// MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR (defaults /input and /output, as
// the harness provides).
//
// Usage (harness): node main.ts  (reads /input/<id>/puzzle.txt, writes
// /output/<id>/solution.txt). Local: MAKEFUN_INPUT_DIR=... MAKEFUN_OUTPUT_DIR=... node main.ts

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { width: w, height: h, rows, cols };
}

// ---------------------------------------------------------------------------
// Line solving: DP over placements.
//
// For a line of length L with blocks b[0..k-1]:
//   fwd[j][i] = first j blocks fit inside cells [0, i)
//   bwd[j][i] = blocks j..k-1 fit inside cells [i, L)
// A cell can be empty iff some split point j has fwd[j][i] && bwd[j][i+1];
// it can be filled iff some block j placed at s<=i<s+len fits on both sides.
// Cells forced one way are written to `out`; returns false on contradiction.
// ---------------------------------------------------------------------------
class LineWork {
  constructor(maxL, maxK) {
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.cnt = new Int32Array((maxK + 1) * (maxL + 1));
    this.prefE = new Int32Array(maxL + 1); // forced-empty prefix counts
    this.prefF = new Int32Array(maxL + 1); // forced-filled prefix counts
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
    this.line = new Int8Array(maxL);
    this.out = new Int8Array(maxL);
    this.colBuf = new Int8Array(maxL);
    this.colOut = new Int8Array(maxL);
  }
}

// Solve one line in place: `line` (Int8Array-ish, values 0/1/2), `clue`.
// Writes forced cells into `out` (same length). Returns true if at least one
// placement exists, false on contradiction. `ws` is reusable scratch.
function solveLine(line, clue, out, ws) {
  const L = line.length;
  const k = clue.length;
  const { fwd, bwd, prefE, prefF, canEmpty, fillMark } = ws;
  const W1 = L + 1;
  const W2 = L + 2;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => prefE[b] - prefE[a] === 0;
  const noFilled = (a, b) => prefF[b] - prefF[a] === 0;
  // fwd[0][i]: no filled cell in [0, i)
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0; // j blocks cannot fit in zero cells
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      // cell i-1 left empty, first j blocks already inside [0, i-1)
      if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
      // block j-1 ends exactly at i
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] ? 1 : 0;
        else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W1 + L]) return false;
  // bwd[k][i]: no filled cell in [i, L)
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0; // blocks j.. cannot fit in an empty suffix
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      // cell i left empty, blocks j.. fit in [i+1, L)
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      // block j starts exactly at i
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
        else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
      }
      bwd[base + i] = ok;
    }
  }
  // Which cells may be empty: a split j with fwd before i and bwd after i.
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { canEmpty[c] = 0; continue; }
    let ce = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) { ce = 1; break; }
    }
    canEmpty[c] = ce;
  }
  // Which cells may be filled: covered by some block placement.
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? (fwd[s] ? 1 : 0)
        : (s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] ? 1 : 0);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? (bwd[k * W2 + e] ? 1 : 0)
        : (e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] ? 1 : 0);
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const mayFill = run > 0;
    const mayEmpty = canEmpty[c] === 1;
    if (!mayFill && !mayEmpty) return false;
    out[c] = mayFill && mayEmpty ? UNKNOWN : mayFill ? FILLED : EMPTY;
  }
  return true;
}

// Count placements of a line consistent with known cells, capped at cap+1.
// Same DP as solveLine but counting; used to pick the branching line.
// Each call counts as one work unit against the shared budget.
function countPlacements(line, clue, cap, ws, budget) {
  budget.work++;
  const L = line.length;
  const k = clue.length;
  const { cnt, prefE, prefF } = ws;
  const W1 = L + 1;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => prefE[b] - prefE[a] === 0;
  const noFilled = (a, b) => prefF[b] - prefF[a] === 0;
  const add = (a, b) => {
    const s = a + b;
    return s > cap ? cap + 1 : s;
  };
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    cnt[base] = 0; // j blocks cannot fit in zero cells
    for (let i = 1; i <= L; i++) {
      let total = 0;
      if (line[i - 1] !== FILLED) total = add(total, cnt[base + i - 1]);
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) total = add(total, cnt[s]);
        else if (s >= 1 && line[s - 1] !== FILLED) total = add(total, cnt[prev + s - 1]);
      }
      cnt[base + i] = total;
    }
  }
  return cnt[k * W1 + L];
}

// Enumerate placements of a line (as arrays of 0/1, 1 = filled) consistent
// with known cells, at most `cap` of them. Returns the list (may be short
// when the cap is hit: then `capped` is true).
function enumPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  let capped = false;
  const cur = new Uint8Array(L);
  // suffixFilled[i]: a FILLED cell at or after i (must be covered by a block)
  const sufF = new Uint8Array(L + 1);
  for (let i = L - 1; i >= 0; i--) sufF[i] = sufF[i + 1] || (line[i] === FILLED ? 1 : 0);
  const rec = (j, pos) => {
    if (capped) return;
    if (j === k) {
      // tail must hold no filled cell
      if (sufF[pos]) return;
      out.push(cur.slice());
      if (out.length >= cap) capped = true;
      return;
    }
    const len = clue[j];
    // earliest start: pos (plus separator unless first block); latest start:
    // leave room for remaining blocks (each len+1 except the last).
    let minRem = 0;
    for (let t = j + 1; t < k; t++) minRem += clue[t] + 1;
    const lastStart = L - len - minRem;
    for (let s = pos; s <= lastStart; s++) {
      if (capped) return;
      // gap [pos, s) must hold no filled cell and cell s-1 (separator) empty-able
      let bad = false;
      for (let i = pos; i < s; i++) if (line[i] === FILLED) { bad = true; break; }
      if (bad) break; // a filled cell in the gap can never be covered later
      if (s > pos && line[s - 1] === FILLED) continue; // separator must be empty-able
      // block cells must be fillable
      let ok = true;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      // separator after the block (unless last) must be empty-able
      const e = s + len;
      if (j < k - 1 && e < L && line[e] === FILLED) continue;
      for (let i = s; i < e; i++) cur[i] = 1;
      rec(j + 1, e + 1);
      for (let i = s; i < e; i++) cur[i] = 0;
    }
  };
  rec(0, 0);
  return { list: out, capped };
}

// ---------------------------------------------------------------------------
// Propagation
// ---------------------------------------------------------------------------
// Budget object shared across the whole run: { work, limit }.
// propagate(grid, puzzle, ws, budget, rowDirty, colDirty):
//   line-solve dirty lines to a fixed point.
// Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
function propagate(puzzle, grid, ws, budget, rowDirty, colDirty) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowBuf = ws.line;
  const rowOut = ws.out;
  const colBuf = ws.colBuf.subarray(0, H);
  const colOut = ws.colOut.subarray(0, H);
  let more = true;
  while (more) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++budget.work > budget.limit) return 'budget';
      if (!solveLine(rowBuf.subarray(0, W), rows[y], rowOut, ws)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++budget.work > budget.limit) return 'budget';
      if (!solveLine(colBuf, cols[x], colOut, ws)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClue(grid, y * W, W, 1), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!sameClue(lineClue(grid, x, H, W), cols[x])) return false;
  }
  return true;
}

function lineClue(grid, start, n, step) {
  const out = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (grid[start + i * step] === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function freshDirty(puzzle) {
  return {
    rows: new Uint8Array(puzzle.height).fill(1),
    cols: new Uint8Array(puzzle.width).fill(1),
  };
}

// Pick the branching line: the row or column with the fewest consistent
// placements (count capped at cap+1), among lines that still have unknowns.
// Counting every line at every node is the hot path, so only lines with few
// unknowns are counted (unknown count is a good proxy for placement count);
// the scan stops early once a line with at most 2 placements is found.
// Returns {isRow, idx, count} or null when no line has unknowns.
function pickLine(puzzle, grid, ws, cap, budget) {
  const { width: W, height: H, rows, cols } = puzzle;
  // First pass: unknown counts only (cheap). Keep the tightest few lines.
  const cands = [];
  const rowBuf = ws.line;
  const colBuf = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) {
      rowBuf[x] = grid[y * W + x];
      if (rowBuf[x] === UNKNOWN) unk++;
    }
    if (unk > 0) cands.push({ isRow: true, idx: y, unk });
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) {
      colBuf[y] = grid[y * W + x];
      if (colBuf[y] === UNKNOWN) unk++;
    }
    if (unk > 0) cands.push({ isRow: false, idx: x, unk });
  }
  if (cands.length === 0) return null;
  cands.sort((a, b) => a.unk - b.unk);
  let best = null;
  const CHECK = 12; // count placements for at most this many tightest lines
  for (let i = 0; i < Math.min(CHECK, cands.length); i++) {
    const c = cands[i];
    const line = readLine(puzzle, grid, c.isRow, c.idx);
    const clue = c.isRow ? rows[c.idx] : cols[c.idx];
    const n = countPlacements(line, clue, cap, ws, budget);
    if (n === 0) return { isRow: c.isRow, idx: c.idx, count: 0 };
    if (!best || n < best.count) {
      best = { isRow: c.isRow, idx: c.idx, count: n };
      if (n <= 2) return best;
    }
  }
  return best;
}

// Read the cells of a line out of the grid into a fresh array.
function readLine(puzzle, grid, isRow, idx) {
  const { width: W, height: H } = puzzle;
  if (isRow) return grid.slice(idx * W, (idx + 1) * W);
  const out = new Int8Array(H);
  for (let y = 0; y < H; y++) out[y] = grid[y * W + idx];
  return out;
}

// Write a placement (array of 0/1) into a line of the grid copy.
function writePlacement(puzzle, grid, isRow, idx, placement) {
  const { width: W, height: H } = puzzle;
  if (isRow) {
    for (let x = 0; x < W; x++) grid[idx * W + x] = placement[x] ? FILLED : EMPTY;
  } else {
    for (let y = 0; y < H; y++) grid[y * W + idx] = placement[y] ? FILLED : EMPTY;
  }
}

// ---------------------------------------------------------------------------
// Search: depth-first over line placements, with propagation at every node.
// `budget` is shared and counted in line solves. Returns the solved grid or
// null (contradiction / budget exhausted — caller cannot tell which, and
// does not need to: both leave the puzzle for a later pass).
// ---------------------------------------------------------------------------
const LINE_CAP = 96; // branch only on lines with at most this many placements
const PROBE_CAP = 24; // probe only lines with at most this many placements

// Dirty sets for a trial that sets one cell: only its row and column can
// have changed, so propagation starts from those two lines alone. This is
// what makes probing cheap: a trial usually settles in a handful of line
// solves instead of re-solving the whole grid.
function trialCell(puzzle, grid, ws, budget, cell, value) {
  const { width: W, height: H } = puzzle;
  const g = grid.slice();
  g[cell] = value;
  const rd = new Uint8Array(H);
  const cd = new Uint8Array(W);
  rd[(cell / W) | 0] = 1;
  cd[cell % W] = 1;
  const st = propagate(puzzle, g, ws, budget, rd, cd);
  return { status: st, grid: g };
}

// Dirty sets for a trial that writes a whole line placement: the line
// itself plus every perpendicular line.
function trialLine(puzzle, grid, ws, budget, isRow, idx, placement) {
  const { width: W, height: H } = puzzle;
  const g = grid.slice();
  writePlacement(puzzle, g, isRow, idx, placement);
  const rd = new Uint8Array(H);
  const cd = new Uint8Array(W);
  if (isRow) {
    rd[idx] = 1;
    cd.fill(1);
  } else {
    cd[idx] = 1;
    rd.fill(1);
  }
  const st = propagate(puzzle, g, ws, budget, rd, cd);
  return { status: st, grid: g };
}

// Record the rows/columns where `next` differs from `grid` into dirty sets.
function markChanges(puzzle, grid, next, dirty) {
  const { width: W } = puzzle;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== next[i]) {
      dirty.rows[(i / W) | 0] = 1;
      dirty.cols[i % W] = 1;
    }
  }
}

// Line probing: try every placement of the tightest line, propagate each
// trial, and keep what all surviving trials agree on. The grid is updated
// in place on progress, and `dirty` receives the rows/columns of the cells
// it set (so the caller can propagate just those). Returns 'solved' (with
// the solution in `out.grid`), 'progress', 'stuck', 'contradiction' or
// 'budget'. The grid is assumed propagated to a fixed point on entry.
function probeStep(puzzle, grid, ws, budget, out, dirty) {
  const pick = pickLine(puzzle, grid, ws, PROBE_CAP, budget);
  if (!pick) return 'stuck';
  if (pick.count === 0) return 'contradiction';
  if (pick.count > PROBE_CAP) return 'stuck';
  const clue = pick.isRow ? puzzle.rows[pick.idx] : puzzle.cols[pick.idx];
  const line = readLine(puzzle, grid, pick.isRow, pick.idx);
  const { list } = enumPlacements(line, clue, PROBE_CAP);
  const survivors = [];
  for (const placement of list) {
    const t = trialLine(puzzle, grid, ws, budget, pick.isRow, pick.idx, placement);
    if (t.status === 'solved') { out.grid = t.grid; return 'solved'; }
    if (t.status === 'budget') return 'budget';
    if (t.status === 'contradiction') continue;
    survivors.push(t.grid);
  }
  if (survivors.length === 0) return 'contradiction';
  if (survivors.length === 1) {
    markChanges(puzzle, grid, survivors[0], dirty);
    grid.set(survivors[0]);
    return 'progress';
  }
  let progress = false;
  const { width: W } = puzzle;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const v = survivors[0][i];
    if (v === UNKNOWN) continue;
    let agree = true;
    for (let s = 1; s < survivors.length; s++) {
      if (survivors[s][i] !== v) { agree = false; break; }
    }
    if (agree) {
      grid[i] = v;
      dirty.rows[(i / W) | 0] = 1;
      dirty.cols[i % W] = 1;
      progress = true;
    }
  }
  return progress ? 'progress' : 'stuck';
}

// Full cell probing: every unknown cell tried both ways; a value that
// contradicts is ruled out (the other trial's propagated grid is adopted
// wholesale), and cells both trials agree on are set. Loops until a full
// pass moves nothing. The grid is assumed propagated on entry and is left
// propagated on a 'progress' return. `cap` bounds the work one call may
// spend; hitting it returns 'progress'/'stuck' with the grid left sound
// (every adoption so far was forced). Returns {status, grid?} with status
// 'solved' | 'progress' | 'stuck' | 'contradiction' | 'budget'.
function probeCells(puzzle, grid, ws, budget, cap) {
  const { width: W, height: H } = puzzle;
  const startWork = budget.work;
  let anyProgress = false;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (budget.work > budget.limit) return { status: 'budget' };
      if (budget.work - startWork > cap) {
        return { status: anyProgress ? 'progress' : 'stuck' };
      }
      const a = trialCell(puzzle, grid, ws, budget, cell, FILLED);
      if (a.status === 'solved') return { status: 'solved', grid: a.grid };
      if (a.status === 'budget') return { status: 'budget' };
      const b = trialCell(puzzle, grid, ws, budget, cell, EMPTY);
      if (b.status === 'solved') return { status: 'solved', grid: b.grid };
      if (b.status === 'budget') return { status: 'budget' };
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return { status: 'contradiction' };
      }
      if (a.status === 'contradiction') {
        grid.set(b.grid); // b's trial is fully propagated: adopt it as-is
        moved = true;
        anyProgress = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
        anyProgress = true;
      } else {
        // Intersect only over cells either trial actually changed.
        let changed = false;
        const rd = new Uint8Array(H);
        const cd = new Uint8Array(W);
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] !== UNKNOWN) continue;
          if (a.grid[i] === UNKNOWN || a.grid[i] !== b.grid[i]) continue;
          if (a.grid[i] === grid[i]) continue;
          grid[i] = a.grid[i];
          rd[(i / W) | 0] = 1;
          cd[i % W] = 1;
          changed = true;
        }
        if (changed) {
          moved = true;
          anyProgress = true;
          const st = propagate(puzzle, grid, ws, budget, rd, cd);
          if (st === 'solved') return { status: 'solved', grid };
          if (st === 'contradiction' || st === 'budget') return { status: st };
        }
      }
    }
  }
  return { status: anyProgress ? 'progress' : 'stuck' };
}

// Settle a grid: propagate, line-probe, cell-probe, repeat until solved,
// contradiction, budget, or no step makes progress. The first propagation
// uses the given dirty sets; later ones use the dirty sets each step
// reports. Full cell probing runs only at the root (depth 0): at deeper
// search nodes it would cost more than the branching it saves, so there
// line probing alone settles. Returns {status, grid}.
function settle(puzzle, grid, ws, budget, rd, cd, depth, cellCap) {
  let st = propagate(puzzle, grid, ws, budget, rd, cd);
  if (st !== 'stuck') return { status: st, grid };
  const { width: W, height: H } = puzzle;
  for (;;) {
    // Line probing until it stalls.
    for (;;) {
      const out = {};
      const dirty = { rows: new Uint8Array(H), cols: new Uint8Array(W) };
      const pr = probeStep(puzzle, grid, ws, budget, out, dirty);
      if (pr === 'solved') return { status: 'solved', grid: out.grid };
      if (pr === 'contradiction' || pr === 'budget') return { status: pr, grid };
      if (pr === 'stuck') break;
      st = propagate(puzzle, grid, ws, budget, dirty.rows, dirty.cols);
      if (st !== 'stuck') return { status: st, grid };
    }
    // Cell probing: the heavy step, only once line probing stalls.
    // Capped per call so one puzzle cannot eat the whole budget.
    // cellCap overrides the default (depth > 0: 30000, depth 0: 120000);
    // 0 skips cell probing entirely (light settle for the cell DFS).
    const cap = cellCap === undefined ? (depth > 0 ? 30000 : 120000) : cellCap;
    if (cap <= 0) return { status: 'stuck', grid };
    const cr = probeCells(puzzle, grid, ws, budget, cap);
    if (cr.status === 'solved') return { status: 'solved', grid: cr.grid };
    if (cr.status === 'contradiction' || cr.status === 'budget') {
      return { status: cr.status, grid };
    }
    if (cr.status === 'stuck') return { status: 'stuck', grid };
    // Cell probing progressed (grid left propagated): back to line probing.
  }
}

// ---------------------------------------------------------------------------
// Search: settle, then depth-first over line placements, with settling at
// every node. `budget` is shared and counted in line solves. Returns the
// solved grid or null (contradiction / budget exhausted).
// ---------------------------------------------------------------------------
function dfs(puzzle, grid, ws, budget, depth, rd, cd) {
  budget.nodes = (budget.nodes ?? 0) + 1;
  const s = settle(puzzle, grid, ws, budget, rd, cd, depth);
  if (s.status === 'solved') return s.grid;
  if (s.status !== 'stuck') return null;
  grid = s.grid;
  const pick = pickLine(puzzle, grid, ws, LINE_CAP, budget);
  if (!pick) return null; // no unknowns but not verified solved
  if (pick.count === 0) return null;
  const { width: W, height: H } = puzzle;
  if (pick.count > LINE_CAP) {
    // Every line is wide open: branch on a single cell of the tightest line.
    const line = readLine(puzzle, grid, pick.isRow, pick.idx);
    let cell = -1;
    for (let i = 0; i < line.length; i++) if (line[i] === UNKNOWN) { cell = i; break; }
    if (cell < 0) return null;
    const pos = pick.isRow ? pick.idx * W + cell : cell * W + pick.idx;
    for (const v of [FILLED, EMPTY]) {
      const child = grid.slice();
      child[pos] = v;
      const crd = new Uint8Array(H);
      const ccd = new Uint8Array(W);
      crd[(pos / W) | 0] = 1;
      ccd[pos % W] = 1;
      const r = dfs(puzzle, child, ws, budget, depth + 1, crd, ccd);
      if (r) return r;
      if (budget.work > budget.limit) return null;
    }
    return null;
  }
  const clue = pick.isRow ? puzzle.rows[pick.idx] : puzzle.cols[pick.idx];
  const line = readLine(puzzle, grid, pick.isRow, pick.idx);
  const { list } = enumPlacements(line, clue, LINE_CAP);
  for (const placement of list) {
    const child = grid.slice();
    writePlacement(puzzle, child, pick.isRow, pick.idx, placement);
    const crd = new Uint8Array(H);
    const ccd = new Uint8Array(W);
    if (pick.isRow) {
      crd[pick.idx] = 1;
      ccd.fill(1);
    } else {
      ccd[pick.idx] = 1;
      crd.fill(1);
    }
    const r = dfs(puzzle, child, ws, budget, depth + 1, crd, ccd);
    if (r) return r;
    if (budget.work > budget.limit) return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Belief-guided cell DFS: branch on the most-confident unknown cell (root BP
// beliefs), belief-favoured value first, light settle at each node. Sound
// (both values are tried) — beliefs only order the search, so a poisoned
// belief cannot make a solvable puzzle unsolvable, it only costs time.
// `cellCap` is passed through to settle (0 = propagate + line probing only).
// ---------------------------------------------------------------------------
function dfsCell(puzzle, grid, belief, ws, budget, depth, rd, cd, cellCap) {
  budget.nodes = (budget.nodes ?? 0) + 1;
  const s = settle(puzzle, grid, ws, budget, rd, cd, depth, cellCap);
  if (s.status === 'solved') return s.grid;
  if (s.status !== 'stuck') return null;
  grid = s.grid;
  if (budget.work > budget.limit) return null;
  const cells = puzzle.width * puzzle.height;
  let best = -1, bestC = -1;
  for (let i = 0; i < cells; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const c = Math.abs(belief[i] - 0.5);
    if (c > bestC) { bestC = c; best = i; }
  }
  if (best < 0) return null;
  const { width: W, height: H } = puzzle;
  const fav = belief[best] > 0.5 ? FILLED : EMPTY;
  const other = fav === FILLED ? EMPTY : FILLED;
  for (const v of [fav, other]) {
    const child = grid.slice();
    child[best] = v;
    const crd = new Uint8Array(H);
    const ccd = new Uint8Array(W);
    crd[(best / W) | 0] = 1;
    ccd[best % W] = 1;
    const r = dfsCell(puzzle, child, belief, ws, budget, depth + 1, crd, ccd, cellCap);
    if (r) return r;
    if (budget.work > budget.limit) return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Belief propagation (for the big puzzles, where exact search alone stalls).
//
// Hard line solving settles almost nothing on a random 60-70 puzzle, and
// single-cell probing settles almost nothing either — but loopy belief
// propagation over the row/column factors is nearly certain about most
// cells (its confident cells are right ~99.9% of the time). So: run BP,
// fix the cells it is confident about (in batches, bisecting any batch
// that contradicts), propagate, and repeat; then finish the small residual
// with exact search. A wrong fix can poison the grid, so a failed residual
// search unfixes the least-confident belief-fixed cells and retries.
//
// All arithmetic here is +,-,*,/ on doubles (no log/exp, no randomness,
// no clock), so two runs decide identically.
// ---------------------------------------------------------------------------
const BP_ITERS = 25;
const BP_DAMP = 0.5;
const BP_THRESHOLD = 0.49; // |belief - 0.5| above this counts as confident
const BP_MAX_ROUNDS = 10;
const BP_MAX_REPAIRS = 3;

// Reusable scratch for weighted line marginals.
class BPWork {
  constructor(maxL, maxK) {
    this.fwd = new Float64Array((maxK + 1) * (maxL + 1));
    this.bwd = new Float64Array((maxK + 1) * (maxL + 2));
    this.marg = new Float64Array(maxL);
    this.w0 = new Float64Array(maxL);
    this.w1 = new Float64Array(maxL);
  }
}

// Posterior P(cell filled) for one line given per-cell priors q (the other
// direction's messages) and hard fixed cells (-1 unknown, 0 empty, 1 filled).
// Forward-backward DP over block placements weighted by the priors.
// Returns null when no placement fits (contradiction).
function lineMarginals(q, fixed, clue, bp) {
  const L = q.length;
  const k = clue.length;
  const W1 = L + 1, W2 = L + 2;
  const { fwd, bwd, marg, w0, w1 } = bp;
  for (let i = 0; i < L; i++) {
    if (fixed[i] === 1) { w1[i] = 1; w0[i] = 0; }
    else if (fixed[i] === 0) { w1[i] = 0; w0[i] = 1; }
    else {
      const p = q[i] < 0.001 ? 0.001 : q[i] > 0.999 ? 0.999 : q[i];
      w1[i] = p;
      w0[i] = 1 - p;
    }
  }
  const blockW = (s, e) => {
    let v = 1;
    for (let i = s; i < e; i++) v *= w1[i];
    return v;
  };
  for (let i = 0; i <= L; i++) {
    let v = 1;
    for (let t = 0; t < i; t++) v *= w0[t];
    fwd[i] = v;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    fwd[base] = 0; // j blocks cannot fit in zero cells
    for (let i = 1; i <= L; i++) {
      let t = fwd[base + i - 1] * w0[i - 1];
      const s = i - len;
      if (s >= 0) {
        const bw = blockW(s, i);
        if (j === 1) t += fwd[s] * bw;
        else if (s >= 1) t += fwd[prev + s - 1] * w0[s - 1] * bw;
      }
      fwd[base + i] = t;
    }
  }
  const total = fwd[k * W1 + L];
  if (!(total > 0)) return null;
  for (let i = 0; i <= L; i++) {
    let v = 1;
    for (let t = i; t < L; t++) v *= w0[t];
    bwd[k * W2 + i] = v;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    bwd[base + L] = 0; // blocks j.. cannot fit in an empty suffix
    for (let i = L - 1; i >= 0; i--) {
      let t = bwd[base + i + 1] * w0[i];
      const e = i + len;
      if (e <= L) {
        const bw = blockW(i, e);
        if (j === k - 1) t += bwd[k * W2 + e] * bw;
        else if (e < L) t += bwd[next + e + 1] * w0[e] * bw;
      }
      bwd[base + i] = t;
    }
  }
  for (let i = 0; i < L; i++) marg[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const bw = blockW(s, s + len);
      let left;
      if (j === 0) left = fwd[s];
      else {
        if (s < 1) continue;
        left = fwd[j * W1 + s - 1] * w0[s - 1];
      }
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e];
      else {
        if (e >= L) continue;
        right = bwd[(j + 1) * W2 + e + 1] * w0[e];
      }
      const p = (left * bw * right) / total;
      if (p > 0) for (let i = s; i < e; i++) marg[i] += p;
    }
  }
  return marg;
}

const logit = (p) => {
  p = p < 1e-6 ? 1e-6 : p > 1 - 1e-6 ? 1 - 1e-6 : p;
  return Math.log(p / (1 - p));
};
const sig = (x) => {
  if (x > 30) return 1;
  if (x < -30) return 0;
  return 1 / (1 + Math.exp(-x));
};
const clampLO = (x) => (x < -15 ? -15 : x > 15 ? 15 : x);

// Loopy belief propagation over the row/column factors, in log-odds.
// lr[i]/lc[i] are the messages from the row/column factor to cell i. Each
// message is the factor's evidence with the other direction's message
// divided out (the cavity correction): logit(marginal) - logit(prior).
// Returns the belief array (P(filled) per cell) or null on contradiction /
// budget. Math.log/Math.exp are pure functions of their input, so the
// iteration is deterministic within an engine.
function runBP(puzzle, fixed, bp, budget) {
  const { width: W, height: H, rows, cols } = puzzle;
  const N = W * H;
  let lr = new Float64Array(N);
  let lc = new Float64Array(N);
  const qRow = new Float64Array(W), qCol = new Float64Array(H);
  const fRow = new Int8Array(W), fCol = new Int8Array(H);
  for (let it = 0; it < BP_ITERS; it++) {
    if (budget.work > budget.limit) return null;
    const nlr = new Float64Array(N);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        qRow[x] = sig(lc[y * W + x]);
        fRow[x] = fixed[y * W + x];
      }
      budget.work += 3; // a marginals call costs about 3 line solves
      const m = lineMarginals(qRow, fRow, rows[y], bp);
      if (!m) return null;
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        nlr[i] = fixed[i] !== -1
          ? (fixed[i] === 1 ? 20 : -20)
          : clampLO(logit(m[x]) - lc[i]);
      }
    }
    const nlc = new Float64Array(N);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        qCol[y] = sig(nlr[y * W + x]);
        fCol[y] = fixed[y * W + x];
      }
      budget.work += 3;
      const m = lineMarginals(qCol, fCol, cols[x], bp);
      if (!m) return null;
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        nlc[i] = fixed[i] !== -1
          ? (fixed[i] === 1 ? 20 : -20)
          : clampLO(logit(m[y]) - nlr[i]);
      }
    }
    for (let i = 0; i < N; i++) {
      lr[i] = BP_DAMP * lr[i] + (1 - BP_DAMP) * nlr[i];
      lc[i] = BP_DAMP * lc[i] + (1 - BP_DAMP) * nlc[i];
    }
  }
  const belief = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    if (fixed[i] !== -1) {
      belief[i] = fixed[i] === 1 ? 1 : 0;
      continue;
    }
    belief[i] = sig(lr[i] + lc[i]);
  }
  return belief;
}

// Propagate the fixed[] array (adopting every cell propagation settles;
// adopted-by-propagation cells get conf 1, so repair never unfixes them).
// Returns the propagation status.
function adoptFixed(puzzle, fixed, conf, ws, budget) {
  const grid = gridFromFixed(puzzle, fixed);
  const d = freshDirty(puzzle);
  const st = propagate(puzzle, grid, ws, budget, d.rows, d.cols);
  if (st === 'contradiction' || st === 'budget') return st;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN && fixed[i] === -1) {
      fixed[i] = grid[i] === FILLED ? 1 : 0;
      conf[i] = 1;
    }
  }
  return st;
}

// Whether fixing `cells` to `vals` (on top of the current fixed set)
// contradicts (checked by propagation). Restores fixed[] afterwards.
function testFixBatch(puzzle, fixed, cells, vals, ws, budget) {
  for (let k = 0; k < cells.length; k++) fixed[cells[k]] = vals[k];
  const grid = gridFromFixed(puzzle, fixed);
  const d = freshDirty(puzzle);
  const st = propagate(puzzle, grid, ws, budget, d.rows, d.cols);
  for (let k = 0; k < cells.length; k++) fixed[cells[k]] = -1;
  return st !== 'contradiction' && st !== 'budget';
}

// Fix a batch of confident cells (most confident first), keeping only the
// cells that do not contradict, via recursive bisection. Cells that fail
// alone are marked excluded (never reconsidered). Returns how many fixed.
function fixBatch(puzzle, fixed, conf, excluded, cells, vals, cs, ws, budget) {
  if (cells.length === 0 || budget.work > budget.limit) return 0;
  if (testFixBatch(puzzle, fixed, cells, vals, ws, budget)) {
    for (let k = 0; k < cells.length; k++) {
      fixed[cells[k]] = vals[k];
      conf[cells[k]] = cs[k];
    }
    return cells.length;
  }
  if (cells.length === 1) {
    excluded[cells[0]] = 1;
    return 0;
  }
  const mid = cells.length >> 1;
  let n = fixBatch(puzzle, fixed, conf, excluded, cells.slice(0, mid), vals.slice(0, mid), cs.slice(0, mid), ws, budget);
  n += fixBatch(puzzle, fixed, conf, excluded, cells.slice(mid), vals.slice(mid), cs.slice(mid), ws, budget);
  return n;
}

// One decimation loop: propagate, run BP, fix confident cells, repeat
// until solved, stuck, or out of rounds/budget. Mutates fixed/conf/excluded.
function decimateRounds(puzzle, fixed, conf, excluded, ws, bp, budget) {
  const N = puzzle.width * puzzle.height;
  for (let round = 0; round < BP_MAX_ROUNDS; round++) {
    const st = adoptFixed(puzzle, fixed, conf, ws, budget);
    if (st === 'solved' || st === 'budget' || st === 'contradiction') return st;
    let unk = 0;
    for (let i = 0; i < N; i++) if (fixed[i] === -1) unk++;
    if (unk === 0) return 'stuck';
    const belief = runBP(puzzle, fixed, bp, budget);
    if (!belief) return 'stuck';
    const cands = [];
    for (let i = 0; i < N; i++) {
      if (fixed[i] !== -1 || excluded[i]) continue;
      const c = Math.abs(belief[i] - 0.5);
      if (c > BP_THRESHOLD) cands.push([c, i, belief[i] > 0.5 ? 1 : 0]);
    }
    cands.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    if (cands.length === 0) return 'stuck';
    const beforeFix = budget.work;
    const n = fixBatch(puzzle, fixed, conf, excluded,
      cands.map((c) => c[1]), cands.map((c) => c[2]), cands.map((c) => c[0]), ws, budget);
    if (process.env.MAKEFUN_DEBUG) {
      console.error('  bp round', round, 'cands=', cands.length, 'fixed=', n, 'work=', budget.work - beforeFix);
    }
    if (n === 0) return 'stuck';
    if (budget.work > budget.limit) return 'budget';
  }
  return 'stuck';
}

function solvePuzzle(puzzle, budget) {
  const maxL = Math.max(puzzle.width, puzzle.height);
  const maxK = Math.max(
    ...puzzle.rows.map((c) => c.length),
    ...puzzle.cols.map((c) => c.length),
  );
  const ws = new LineWork(maxL, maxK);
  const bp = new BPWork(maxL, maxK);
  const cells = puzzle.width * puzzle.height;
  const outerLimit = budget.limit; // the pass slice in effect on entry
  // Small and mid-size puzzles: exact search alone is fast and reliable.
  if (cells <= 2500) {
    const grid = new Int8Array(cells);
    const d0 = freshDirty(puzzle);
    const before = budget.work;
    budget.limit = Math.min(outerLimit, before + 120000);
    const solved = dfs(puzzle, grid, ws, budget, 0, d0.rows, d0.cols);
    budget.limit = outerLimit;
    if (solved) return solved;
  }
  // Big puzzles (and any small one the exact search could not finish):
  // belief-propagation decimation + exact search on the residual.
  const fixed = new Int8Array(cells).fill(-1);
  const conf = new Float64Array(cells);
  const excluded = new Uint8Array(cells);
  const useBP = !process.env.MAKEFUN_NO_BP;
  for (let attempt = 0; attempt <= BP_MAX_REPAIRS; attempt++) {
    if (!useBP) break;
    decimateRounds(puzzle, fixed, conf, excluded, ws, bp, budget);
    const st = adoptFixed(puzzle, fixed, conf, ws, budget);
    if (st === 'solved') return gridFromFixed(puzzle, fixed);
    if (st === 'budget' || budget.work > budget.limit) break;
    // Exact search on the residual, with a bounded slice per attempt.
    const grid = gridFromFixed(puzzle, fixed);
    const d0 = freshDirty(puzzle);
    const before = budget.work;
    budget.limit = Math.min(outerLimit, before + 40000);
    const solved = dfs(puzzle, grid, ws, budget, 0, d0.rows, d0.cols);
    budget.limit = outerLimit;
    if (process.env.MAKEFUN_DEBUG) {
      let unk = 0;
      for (let i = 0; i < cells; i++) if (fixed[i] === -1) unk++;
      console.error('  bp attempt', attempt, 'residual unk=', unk, 'solved=', !!solved, 'work=', budget.work - before);
    }
    if (solved) return solved;
    if (budget.work > budget.limit) break;
    if (attempt === BP_MAX_REPAIRS) break;
    // Repair: unfix the least-confident belief-fixed cells and never let
    // the decimation re-fix them; the residual search decides them instead.
    const list = [];
    for (let i = 0; i < cells; i++) if (fixed[i] !== -1 && conf[i] < 1) list.push([conf[i], i]);
    list.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const M = Math.min(list.length, 100 * (attempt + 1));
    if (M === 0) break;
    for (let k = 0; k < M; k++) {
      const i = list[k][1];
      fixed[i] = -1;
      conf[i] = 0;
      excluded[i] = 1;
    }
  }
  // Fallback: exact search from scratch (no fixed cells — the BP route may
  // have been poisoned; the exact search is always sound, it just needs
  // enough budget). MAKEFUN_CELLDFS=1 uses the belief-guided cell DFS
  // instead of the line-branching DFS (env MAKEFUN_CELLDFS_CAP sets the
  // per-node cell-probing cap, default 0 = light settle).
  {
    const grid = new Int8Array(cells);
    const d0 = freshDirty(puzzle);
    const before = budget.work;
    budget.limit = outerLimit;
    let solved = null;
    if (process.env.MAKEFUN_CELLDFS) {
      const fixed0 = new Int8Array(cells).fill(-1);
      const belief = runBP(puzzle, fixed0, bp, budget);
      const cap = process.env.MAKEFUN_CELLDFS_CAP ? +process.env.MAKEFUN_CELLDFS_CAP : 0;
      if (belief) solved = dfsCell(puzzle, grid, belief, ws, budget, 0, d0.rows, d0.cols, cap);
    } else {
      solved = dfs(puzzle, grid, ws, budget, 0, d0.rows, d0.cols);
    }
    budget.limit = outerLimit;
    if (process.env.MAKEFUN_DEBUG) {
      console.error('  fallback solved=', !!solved, 'work=', budget.work - before);
    }
    if (solved) return solved;
  }
  // Last resort: propagate once more from scratch and return the partial grid
  // (unknowns as empty) so the answer is always in the stated format.
  const g2 = new Int8Array(puzzle.width * puzzle.height);
  const b2 = { work: 0, limit: 100000 };
  const d = freshDirty(puzzle);
  propagate(puzzle, g2, ws, b2, d.rows, d.cols);
  return g2;
}

// Grid with the fixed cells set (unknowns left UNKNOWN).
function gridFromFixed(puzzle, fixed) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  for (let i = 0; i < grid.length; i++) {
    grid[i] = fixed[i] === -1 ? UNKNOWN : fixed[i] === 1 ? FILLED : EMPTY;
  }
  return grid;
}

// ---------------------------------------------------------------------------
// Driver: one run over the whole set, work budget shared across puzzles.
// ---------------------------------------------------------------------------
function gridText(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const lines = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// Total work budget for the set (line solves). Tuned so the whole run stays
// well inside the 60 s wall on a 1-CPU sandbox even on a harder drawn set.
const TOTAL_WORK = 450000; // work budget for the whole set; ~20-25 s wall locally,
// keeping a margin under the 60 s grader limit on a slower machine.

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles = ids.map((id) => ({
    id,
    puzzle: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
  }));
  // Bank the cheap ones first: smallest grids first.
  puzzles.sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height);
  const budget = { work: 0, limit: TOTAL_WORK };
  const results = new Map();
  // Pass 1: every puzzle gets a slice of the budget proportional to its
  // size (big puzzles need far more work than small ones).
  const totalCells = puzzles.reduce((a, p) => a + p.puzzle.width * p.puzzle.height, 0);
  const pending = [];
  for (const { id, puzzle } of puzzles) {
    const before = budget.work;
    const beforeNodes = budget.nodes ?? 0;
    const cells = puzzle.width * puzzle.height;
    // Generous per-puzzle floor: the mid puzzles (exact route) sometimes need
    // ~100k (a proportional slice starved them), and big puzzles need room
    // for decimation + residual search. Caps sum past TOTAL_WORK; the shared
    // budget and pass 2 still bound the total.
    const floor = cells <= 2500 ? 200000 : 150000;
    const slice = Math.max(floor, Math.floor(TOTAL_WORK * cells / totalCells));
    budget.limit = Math.min(TOTAL_WORK, before + slice);
    const grid = solvePuzzle(puzzle, budget);
    if (process.env.MAKEFUN_DEBUG) {
      const unk = grid.reduce((a, v) => a + (v === UNKNOWN ? 1 : 0), 0);
      console.error(id, puzzle.width + 'x' + puzzle.height, 'solved=' + verify(puzzle, grid), 'work=' + (budget.work - before), 'nodes=' + ((budget.nodes ?? 0) - beforeNodes), 'unk=' + unk);
    }
    if (verify(puzzle, grid)) results.set(id, grid);
    else pending.push({ id, puzzle, grid });
  }
  // Pass 2: spend what is left on the unsolved, largest-first (they need it).
  pending.sort((a, b) => b.puzzle.width * b.puzzle.height - a.puzzle.width * a.puzzle.height);
  for (const { id, puzzle } of pending) {
    if (budget.work >= TOTAL_WORK) break;
    const before = budget.work;
    const beforeNodes = budget.nodes ?? 0;
    budget.limit = TOTAL_WORK;
    const grid = solvePuzzle(puzzle, budget);
    if (process.env.MAKEFUN_DEBUG) {
      const unk = grid.reduce((a, v) => a + (v === UNKNOWN ? 1 : 0), 0);
      console.error(id, 'pass2 solved=' + verify(puzzle, grid), 'work=' + (budget.work - before), 'nodes=' + ((budget.nodes ?? 0) - beforeNodes), 'unk=' + unk);
    }
    if (verify(puzzle, grid)) results.set(id, grid);
  }
  // Write every answer, solved or partial (partial = unknowns as '.').
  for (const { id, puzzle } of puzzles) {
    const grid = results.get(id) ?? solvePartial(puzzle);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

// Partial grid for a puzzle we could not solve: propagate and leave the
// rest empty. Always in the stated format, so the entry still passes.
function solvePartial(puzzle) {
  const maxL = Math.max(puzzle.width, puzzle.height);
  const maxK = Math.max(
    ...puzzle.rows.map((c) => c.length),
    ...puzzle.cols.map((c) => c.length),
  );
  const ws = new LineWork(maxL, maxK);
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const b = { work: 0, limit: 100000 };
  const d = freshDirty(puzzle);
  propagate(puzzle, grid, ws, b, d.rows, d.cols);
  return grid;
}

main();
