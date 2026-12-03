// Nonogram solver — my own implementation.
// Strategy: exact line solving (forward/backward DP) to a fixed point, full
// probing at the root, then depth-first search where every node runs focused
// probing (both trials of each unknown cell of the most constrained line)
// before branching. A deterministic simulated-annealing fallback (flip
// distance cost) runs on puzzles the search cannot finish, inside a fixed
// move budget. All limits are deterministic work counts, never wall-clock
// (a wall-clock valve only guards the 60 s harness budget and should never
// bind). Only node:fs / node:path are used.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const w = Number(parts[0]);
  const h = Number(parts[1]);
  const clue = (l: string): number[] => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x] ?? '0'));
  return { w, h, rows, cols };
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------------------------------------------------------------------------
// Line solver: exact, via forward/backward placement DP. Scratch buffers are
// allocated once per puzzle and reused across every call.
// ---------------------------------------------------------------------------
class LineSolver {
  maxL: number;
  maxK: number;
  fwd: Uint8Array;
  bwd: Uint8Array;
  emptyPref: Int32Array;
  filledPref: Int32Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  constructor(maxL: number, maxK: number) {
    this.maxL = maxL;
    this.maxK = maxK;
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.emptyPref = new Int32Array(maxL + 1);
    this.filledPref = new Int32Array(maxL + 1);
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
  }
  // Solve one line in place: `line` holds current cells, `out` receives the
  // refined cells (cells every consistent placement agrees on). Returns
  // false on contradiction.
  solve(line: Int8Array, L: number, clue: number[], out: Int8Array): boolean {
    const k = clue.length;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const W1 = L + 1;
    const W2 = L + 2;
    const emptyPref = this.emptyPref;
    const filledPref = this.filledPref;
    emptyPref[0] = 0;
    filledPref[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyPref[b] - emptyPref[a] === 0;
    const noFilled = (a: number, b: number): boolean => filledPref[b] - filledPref[a] === 0;
    // Boundary cells the DP loops never write but do read (fwd[j][0],
    // bwd[j][L]): with buffers reused across lines they must be reset here,
    // or stale values from an earlier line make impossible placements look
    // possible and the solver settles almost nothing.
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    // fwd[j*W1+i]: blocks 0..j-1 fit inside [0,i).
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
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
    // bwd[j*W2+i]: blocks j..k-1 fit inside [i,L).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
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
    // Cells that may be empty: some split point j with fwd before, bwd after.
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) { this.canEmpty[c] = 0; continue; }
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { e = 1; break; }
      }
      this.canEmpty[c] = e;
    }
    // Cells that may be filled: covered by some feasible block placement.
    for (let i = 0; i <= L; i++) this.fillMark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        this.fillMark[s]++;
        this.fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.fillMark[c];
      const f = run > 0;
      const e = this.canEmpty[c] === 1;
      if (!f && !e) return false;
      if (line[c] === FILLED) {
        if (!f) return false;
        out[c] = FILLED;
      } else if (line[c] === EMPTY) {
        if (!e) return false;
        out[c] = EMPTY;
      } else {
        out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
      }
    }
    return true;
  }
}

// ---------------------------------------------------------------------------
// Solver for one puzzle: propagation with a change trail (so DFS can undo),
// probing, and iterative depth-first search.
// ---------------------------------------------------------------------------
type SettleStatus = 'solved' | 'stuck' | 'contradiction' | 'over';

class Solver {
  p: Puzzle;
  ls: LineSolver;
  work: number; // line solves spent
  workLimit: number;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  trail: number[]; // cells set (UNKNOWN -> known) since the last marker
  guide: Int8Array | null = null; // optional value-order guide (e.g. SA best grid)
  probeEvery = 1; // run focused probing every Nth DFS node (1 = every node)
  nodes = 0; // DFS nodes visited
  probeCap = 6000; // max line solves one ordered-probe call may spend
  randFlip = 0; // probability of flipping the branch value order (0 = deterministic)
  rngState = 1;
  rng(): number {
    let s = this.rngState;
    s ^= (s << 13) >>> 0; s ^= s >>> 17; s ^= (s << 5) >>> 0;
    this.rngState = s >>> 0;
    return (this.rngState >>> 0) / 4294967296;
  }
  constructor(p: Puzzle, workLimit: number) {
    this.p = p;
    let maxK = 0;
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    this.ls = new LineSolver(Math.max(p.w, p.h), maxK);
    this.work = 0;
    this.workLimit = workLimit;
    this.rowBuf = new Int8Array(p.w);
    this.rowOut = new Int8Array(p.w);
    this.colBuf = new Int8Array(p.h);
    this.colOut = new Int8Array(p.h);
    this.trail = [];
  }
  // Verify a full grid against every clue.
  verify(grid: Int8Array): boolean {
    const { w, h, rows, cols } = this.p;
    for (let y = 0; y < h; y++) {
      if (!this.lineMatches(grid, y * w, 1, w, rows[y])) return false;
    }
    for (let x = 0; x < w; x++) {
      if (!this.lineMatches(grid, x, w, h, cols[x])) return false;
    }
    return true;
  }
  lineMatches(grid: Int8Array, start: number, step: number, L: number, clue: number[]): boolean {
    let run = 0;
    let bi = 0;
    for (let i = 0; i < L; i++) {
      const c = grid[start + i * step];
      if (c === FILLED) run++;
      else if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
    if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
    }
    return bi === clue.length;
  }
  // Line solving to a fixed point on `grid` (mutated; changes recorded on
  // the trail). dirtyRows/dirtyCols mark the lines to start from (null =
  // all). Returns status; 'over' when the work limit is hit.
  settle(grid: Int8Array, dirtyRows: Uint8Array | null, dirtyCols: Uint8Array | null): SettleStatus {
    const { w, h, rows, cols } = this.p;
    const rowDirty = dirtyRows ?? new Uint8Array(h).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(w).fill(1);
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < h; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < w; x++) {
          const v = grid[y * w + x];
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.workLimit) return 'over';
        if ((this.work & 1023) === 0 && Date.now() > DEADLINE_MS) return 'over';
        if (!this.ls.solve(this.rowBuf, w, rows[y], this.rowOut)) return 'contradiction';
        for (let x = 0; x < w; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            const idx = y * w + x;
            grid[idx] = this.rowOut[x];
            this.trail.push(idx);
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < w; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < h; y++) {
          const v = grid[y * w + x];
          this.colBuf[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.workLimit) return 'over';
        if ((this.work & 1023) === 0 && Date.now() > DEADLINE_MS) return 'over';
        if (!this.ls.solve(this.colBuf, h, cols[x], this.colOut)) return 'contradiction';
        for (let y = 0; y < h; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            const idx = y * w + x;
            grid[idx] = this.colOut[y];
            this.trail.push(idx);
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }
  // Settle a copy of `grid` with one cell forced; returns the copy + status.
  trial(grid: Int8Array, cell: number, value: number): { g: Int8Array; st: SettleStatus; settled: number } {
    const { w, h } = this.p;
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(h);
    const dc = new Uint8Array(w);
    dr[(cell / w) | 0] = 1;
    dc[cell % w] = 1;
    const before = this.trail.length;
    const st = this.settle(g, dr, dc);
    const settled = this.trail.length - before;
    this.trail.length = before; // trials run on a copy; drop their trail
    return { g, st, settled };
  }
  // The line (row or column) with the fewest unknown cells. Returns
  // {isRow, index, cells: unknown cell indices (in line order), count}.
  shortestLine(grid: Int8Array): { isRow: boolean; index: number; cells: number[]; count: number } {
    const { w, h } = this.p;
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestIndex = 0;
    let bestCells: number[] = [];
    for (let y = 0; y < h; y++) {
      const cells: number[] = [];
      for (let x = 0; x < w; x++) if (grid[y * w + x] === UNKNOWN) cells.push(y * w + x);
      if (cells.length > 0 && cells.length < bestCount) {
        bestCount = cells.length; bestIsRow = true; bestIndex = y; bestCells = cells;
        if (bestCount === 1) break;
      }
    }
    if (bestCount > 1) {
      for (let x = 0; x < w; x++) {
        const cells: number[] = [];
        for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) cells.push(y * w + x);
        if (cells.length > 0 && cells.length < bestCount) {
          bestCount = cells.length; bestIsRow = false; bestIndex = x; bestCells = cells;
          if (bestCount === 1) break;
        }
      }
    }
    return { isRow: bestIsRow, index: bestIndex, cells: bestCells, count: bestCount };
  }
  // Ordered probing: try both values for unknown cells, visiting lines in
  // order of increasing unknown count (most constrained first), so the
  // cheapest informative trials run first. A value that contradicts is ruled
  // out (the other set); cells both trials agree on are set. Applies the
  // first forced value / agreement found and returns 'moved' (the caller
  // re-probes), or 'idle' when a full scan moves nothing or the per-call
  // work cap is hit. `branchHint` is filled with trial info for the branch
  // cell choice.
  focusedProbe(grid: Int8Array, branchHint: { cell: number; preferFilled: boolean }): SettleStatus | 'moved' | 'idle' {
    const { w, h } = this.p;
    // Lines ordered by unknown count.
    type LineRef = { isRow: boolean; index: number; cells: number[] };
    const lines: LineRef[] = [];
    for (let y = 0; y < h; y++) {
      const cells: number[] = [];
      for (let x = 0; x < w; x++) if (grid[y * w + x] === UNKNOWN) cells.push(y * w + x);
      if (cells.length > 0) lines.push({ isRow: true, index: y, cells });
    }
    for (let x = 0; x < w; x++) {
      const cells: number[] = [];
      for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) cells.push(y * w + x);
      if (cells.length > 0) lines.push({ isRow: false, index: x, cells });
    }
    if (lines.length === 0) return 'idle';
    lines.sort((a, b) => a.cells.length - b.cells.length);
    const workStart = this.work;
    let bestCell = -1;
    let bestScore = -1;
    let bestPreferFilled = true;
    const seen = new Uint8Array(w * h);
    for (const line of lines) {
      for (const cell of line.cells) {
        if (seen[cell]) continue;
        seen[cell] = 1;
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work - workStart > this.probeCap) {
          branchHint.cell = bestCell;
          branchHint.preferFilled = bestPreferFilled;
          return 'idle';
        }
        const a = this.trial(grid, cell, FILLED);
        if (a.st === 'solved') { grid.set(a.g); return 'solved'; }
        if (this.work > this.workLimit) return 'over';
        const b = this.trial(grid, cell, EMPTY);
        if (b.st === 'solved') { grid.set(b.g); return 'solved'; }
        if (this.work > this.workLimit) return 'over';
        if (a.st === 'contradiction' && b.st === 'contradiction') return 'contradiction';
        const score = Math.min(a.settled, b.settled);
        if (score > bestScore) { bestScore = score; bestCell = cell; bestPreferFilled = a.settled >= b.settled; }
        if (a.st === 'contradiction' || b.st === 'contradiction') {
          const keep = a.st === 'contradiction' ? b : a;
          const dr = new Uint8Array(h);
          const dc = new Uint8Array(w);
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && keep.g[i] !== UNKNOWN) {
              this.trail.push(i);
              dr[(i / w) | 0] = 1;
              dc[i % w] = 1;
            }
          }
          grid.set(keep.g);
          const st = this.settle(grid, dr, dc);
          if (st !== 'stuck') return st;
          return 'moved';
        }
        // Agreement: cells both trials settle the same way.
        let changed = false;
        const dr = new Uint8Array(h);
        const dc = new Uint8Array(w);
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.g[i] !== UNKNOWN && a.g[i] === b.g[i]) {
            grid[i] = a.g[i];
            this.trail.push(i);
            dr[(i / w) | 0] = 1;
            dc[i % w] = 1;
            changed = true;
          }
        }
        if (changed) {
          const st = this.settle(grid, dr, dc);
          if (st !== 'stuck') return st;
          return 'moved';
        }
      }
    }
    branchHint.cell = bestCell;
    branchHint.preferFilled = bestPreferFilled;
    return 'idle';
  }
  // Full probing pass over every unknown cell (root only): same rules as
  // focused probing but across the whole grid, repeated until a pass moves
  // nothing.
  fullProbe(grid: Int8Array): SettleStatus {
    let st = this.settle(grid, null, null);
    if (st !== 'stuck') return st;
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (a.st === 'solved') { grid.set(a.g); return 'solved'; }
        if (this.work > this.workLimit) return 'over';
        const b = this.trial(grid, cell, EMPTY);
        if (b.st === 'solved') { grid.set(b.g); return 'solved'; }
        if (this.work > this.workLimit) return 'over';
        if (a.st === 'contradiction' && b.st === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.st === 'contradiction') {
          for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN && b.g[i] !== UNKNOWN) this.trail.push(i);
          grid.set(b.g); changed = true;
        } else if (b.st === 'contradiction') {
          for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN && a.g[i] !== UNKNOWN) this.trail.push(i);
          grid.set(a.g); changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.g[i] !== UNKNOWN && a.g[i] === b.g[i]) {
              grid[i] = a.g[i];
              this.trail.push(i);
              changed = true;
            }
          }
        }
        if (changed) {
          moved = true;
          st = this.settle(grid, null, null);
          if (st !== 'stuck') return st;
        }
      }
    }
    return 'stuck';
  }
  // Iterative DFS with trail undo. `grid` is mutated; on success it holds a
  // solution. Returns true if solved. Dirty row/column flags persist across
  // nodes so each settle only re-solves lines that actually changed.
  dfs(grid: Int8Array): boolean {
    const { w, h } = this.p;
    type Frame = { cell: number; mark: number; triedSecond: boolean; firstValue: number };
    const frames: Frame[] = [];
    const hint = { cell: -1, preferFilled: true };
    const dr = new Uint8Array(h).fill(1);
    const dc = new Uint8Array(w).fill(1);
    for (;;) {
      this.nodes++;
      const st = this.settle(grid, dr, dc);
      if (st === 'solved') return true;
      if (st === 'over') return false;
      if (st === 'contradiction') {
        if (!this.backtrack(grid, frames, dr, dc)) return false;
        continue;
      }
      // stuck: focused probing first (unless this node skips it).
      if (this.nodes % this.probeEvery === 0) {
        const pr = this.focusedProbe(grid, hint);
        if (pr === 'solved') return true;
        if (pr === 'over') return false;
        if (pr === 'contradiction') {
          if (!this.backtrack(grid, frames, dr, dc)) return false;
          continue;
        }
        if (pr === 'moved') continue;
      }
      // idle (or probing skipped): branch.
      let cell = hint.cell;
      if (this.nodes % this.probeEvery !== 0 || cell < 0 || grid[cell] !== UNKNOWN) {
        const line = this.shortestLine(grid);
        if (line.count === Infinity) return this.verify(grid);
        cell = line.cells[0];
      }
      const firstValue0 = this.guide ? this.guide[cell] : hint.preferFilled ? FILLED : EMPTY;
      const firstValue = this.randFlip > 0 && this.rng() < this.randFlip
        ? firstValue0 === FILLED ? EMPTY : FILLED
        : firstValue0;
      const mark = this.trail.length;
      frames.push({ cell, mark, triedSecond: false, firstValue });
      grid[cell] = firstValue;
      this.trail.push(cell);
      dr[(cell / w) | 0] = 1;
      dc[cell % w] = 1;
    }
  }
  backtrack(grid: Int8Array, frames: { cell: number; mark: number; triedSecond: boolean; firstValue: number }[], dr: Uint8Array, dc: Uint8Array): boolean {
    const { w } = this.p;
    while (frames.length > 0) {
      const f = frames[frames.length - 1];
      // Undo everything set after this frame's mark (and the branch cell).
      while (this.trail.length > f.mark) {
        const idx = this.trail.pop() as number;
        grid[idx] = UNKNOWN;
        dr[(idx / w) | 0] = 1;
        dc[idx % w] = 1;
      }
      if (!f.triedSecond) {
        // Try the other value for this cell.
        f.triedSecond = true;
        const other = f.firstValue === FILLED ? EMPTY : FILLED;
        grid[f.cell] = other;
        this.trail.push(f.cell);
        dr[(f.cell / w) | 0] = 1;
        dc[f.cell % w] = 1;
        return true;
      }
      frames.pop();
    }
    return false;
  }
  solve(grid: Int8Array): boolean {
    // Root: full probing (bounded by the same work limit). For large puzzles
    // full probing costs a lot and settles ~nothing, so skip it there and go
    // straight to search.
    const area = this.p.w * this.p.h;
    const st = area <= 2600 ? this.fullProbe(grid) : this.settle(grid, null, null);
    if (st === 'solved') return true;
    if (st === 'contradiction') return false;
    if (st === 'over') return false;
    return this.dfs(grid);
  }
}

// ---------------------------------------------------------------------------
// Simulated annealing fallback: block-shift moves. Each row always keeps a
// placement satisfying its own clue exactly, so the cost is only the columns'
// flip distance; a move shifts one block of one row by one cell, touching
// exactly two columns. Occasional whole-row re-placements ("jumps") escape
// local minima. Deterministic: own xorshift RNG seeded from the puzzle,
// fixed move budget.
// ---------------------------------------------------------------------------
class Annealer {
  p: Puzzle;
  pref: Int16Array;
  prev: Int16Array;
  cur: Int16Array;
  colLine: Uint8Array;
  seed: number;
  constructor(p: Puzzle, seed: number) {
    this.p = p;
    const L = Math.max(p.w, p.h) + 1;
    this.pref = new Int16Array(L);
    this.prev = new Int16Array(L);
    this.cur = new Int16Array(L);
    this.colLine = new Uint8Array(p.h);
    this.seed = seed >>> 0;
  }
  rnd(): number {
    let s = this.seed;
    s ^= (s << 13) >>> 0; s ^= s >>> 17; s ^= (s << 5) >>> 0;
    this.seed = s >>> 0;
    return (this.seed >>> 0) / 4294967296;
  }
  // Minimum flips for `line` (Uint8Array of 0/1, length L) to satisfy clue.
  flipDist(line: Uint8Array, L: number, clue: number[]): number {
    const pref = this.pref;
    const prev = this.prev;
    const cur = this.cur;
    let total = 0;
    let sumLen = 0;
    pref[0] = 0;
    for (let i = 0; i < L; i++) { total += line[i]; pref[i + 1] = pref[i] + line[i]; }
    for (const b of clue) sumLen += b;
    const k = clue.length;
    if (k === 0) return total;
    for (let i = 0; i <= L; i++) prev[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      cur[0] = -1000000;
      for (let i = 1; i <= L; i++) {
        let best = cur[i - 1];
        const s = i - len;
        if (s >= 0) {
          let base = -1e9;
          if (j === 0) base = 0;
          else if (s >= 1) base = prev[s - 1];
          if (base > -1e8) {
            const cand = base + (pref[i] - pref[s]);
            if (cand > best) best = cand;
          }
        }
        cur[i] = best;
      }
      for (let i = 0; i <= L; i++) prev[i] = cur[i];
    }
    return total + sumLen - 2 * prev[L];
  }
  colCost(g: Uint8Array, x: number): number {
    const { w, h } = this.p;
    for (let y = 0; y < h; y++) this.colLine[y] = g[y * w + x];
    return this.flipDist(this.colLine, h, this.p.cols[x]);
  }
  // A random placement of one row's clue: distribute the free cells over the
  // gaps between/around the blocks.
  randPlacement(clue: number[], L: number, out: Uint8Array): number[] {
    const k = clue.length;
    const sumLen = clue.reduce((a, b) => a + b, 0);
    const free = L - sumLen - (k > 0 ? k - 1 : 0);
    const gaps = k + 1;
    const cuts: number[] = [];
    for (let i = 0; i < gaps - 1; i++) cuts.push((this.rnd() * (free + 1)) | 0);
    cuts.sort((a, b) => a - b);
    const gap: number[] = [];
    let pc = 0;
    for (const c of cuts) { gap.push(c - pc); pc = c; }
    gap.push(free - pc);
    for (let i = 0; i < L; i++) out[i] = 0;
    const starts: number[] = [];
    let pos = gap[0];
    for (let j = 0; j < k; j++) {
      starts.push(pos);
      for (let t = 0; t < clue[j]; t++) out[pos + t] = 1;
      pos += clue[j] + 1 + gap[j + 1];
    }
    return starts;
  }
  toInt8(g: Uint8Array): Int8Array {
    const out = new Int8Array(g.length);
    for (let i = 0; i < g.length; i++) out[i] = g[i] === 1 ? FILLED : EMPTY;
    return out;
  }
  // Run up to `moves` moves; returns a solved grid or null. `best` is
  // updated (in place) with the lowest-cost grid seen.
  run(startGrid: Int8Array, moves: number, best: { grid: Int8Array; cost: number }): Int8Array | null {
    const { w, h } = this.p;
    const N = w * h;
    void startGrid;
    const g = new Uint8Array(N);
    const starts: number[][] = [];
    const rowBuf = new Uint8Array(w);
    for (let y = 0; y < h; y++) {
      const st = this.randPlacement(this.p.rows[y], w, rowBuf);
      for (let x = 0; x < w; x++) g[y * w + x] = rowBuf[x];
      starts.push(st);
    }
    const cc = new Int16Array(w);
    let cost = 0;
    for (let x = 0; x < w; x++) { cc[x] = this.colCost(g, x); cost += cc[x]; }
    const noteBest = (): void => {
      if (cost < best.cost) {
        best.cost = cost;
        for (let i = 0; i < N; i++) best.grid[i] = g[i] === 1 ? FILLED : EMPTY;
      }
    };
    noteBest();
    if (cost === 0) return this.toInt8(g);
    const cycles = 4;
    const perCycle = Math.max(1, Math.floor(moves / cycles));
    for (let cyc = 0; cyc < cycles; cyc++) {
      let T = 1.5;
      const cool = Math.pow(0.01 / 1.5, 1 / perCycle);
      for (let m = 0; m < perCycle; m++) {
        if (cost === 0) return this.toInt8(g);
        if ((m & 4095) === 0 && Date.now() > DEADLINE_MS) return null;
        // Occasional whole-row re-placement (jump).
        if (this.rnd() < 0.005) {
          const y = (this.rnd() * h) | 0;
          const clue = this.p.rows[y];
          if (clue.length === 0) continue;
          const oldRow = new Uint8Array(w);
          for (let x = 0; x < w; x++) oldRow[x] = g[y * w + x];
          const st = this.randPlacement(clue, w, rowBuf);
          const changed: number[] = [];
          for (let x = 0; x < w; x++) {
            if (rowBuf[x] !== oldRow[x]) { g[y * w + x] = rowBuf[x]; changed.push(x); }
          }
          if (changed.length === 0) continue;
          let d = 0;
          const olds = new Int16Array(changed.length);
          for (let i = 0; i < changed.length; i++) { olds[i] = cc[changed[i]]; d -= cc[changed[i]]; }
          for (let i = 0; i < changed.length; i++) { cc[changed[i]] = this.colCost(g, changed[i]); d += cc[changed[i]]; }
          if (d <= 0 || this.rnd() < Math.exp(-d / T)) {
            cost += d;
            starts[y] = st;
            noteBest();
          } else {
            for (let x = 0; x < w; x++) g[y * w + x] = oldRow[x];
            for (let i = 0; i < changed.length; i++) cc[changed[i]] = olds[i];
          }
          T *= cool;
          continue;
        }
        // Block shift by one cell.
        const y = (this.rnd() * h) | 0;
        const clue = this.p.rows[y];
        const k = clue.length;
        if (k === 0) continue;
        const bi = (this.rnd() * k) | 0;
        const s = starts[y][bi];
        const len = clue[bi];
        const dir = this.rnd() < 0.5 ? -1 : 1;
        if (dir === 1) {
          if (s + len >= w || g[y * w + s + len] === 1) continue;
          if (bi + 1 < k && starts[y][bi + 1] <= s + len + 1) continue;
          const x0 = s;
          const x1 = s + len;
          const o = cc[x0] + cc[x1];
          g[y * w + x0] = 0;
          g[y * w + x1] = 1;
          const n0 = this.colCost(g, x0);
          const n1 = this.colCost(g, x1);
          const d = n0 + n1 - o;
          if (d <= 0 || this.rnd() < Math.exp(-d / T)) {
            cc[x0] = n0; cc[x1] = n1; cost += d; starts[y][bi] = s + 1; noteBest();
          } else {
            g[y * w + x0] = 1; g[y * w + x1] = 0;
          }
        } else {
          if (s - 1 < 0 || g[y * w + s - 1] === 1) continue;
          if (bi > 0 && starts[y][bi - 1] + clue[bi - 1] >= s - 1) continue;
          const x0 = s + len - 1;
          const x1 = s - 1;
          const o = cc[x0] + cc[x1];
          g[y * w + x0] = 0;
          g[y * w + x1] = 1;
          const n0 = this.colCost(g, x0);
          const n1 = this.colCost(g, x1);
          const d = n0 + n1 - o;
          if (d <= 0 || this.rnd() < Math.exp(-d / T)) {
            cc[x0] = n0; cc[x1] = n1; cost += d; starts[y][bi] = s - 1; noteBest();
          } else {
            g[y * w + x0] = 1; g[y * w + x1] = 0;
          }
        }
        T *= cool;
      }
      // Restart the next cycle from the best grid found so far.
      for (let i = 0; i < N; i++) g[i] = best.grid[i] === FILLED ? 1 : 0;
      // Rebuild block starts from the best grid.
      for (let y = 0; y < h; y++) {
        const st: number[] = [];
        let x = 0;
        const clue = this.p.rows[y];
        let bi = 0;
        while (x < w && bi < clue.length) {
          if (g[y * w + x] === 1) { st.push(x); x += clue[bi]; bi++; }
          else x++;
        }
        starts[y] = st;
      }
      cost = 0;
      for (let x = 0; x < w; x++) { cc[x] = this.colCost(g, x); cost += cc[x]; }
      if (cost === 0) return this.toInt8(g);
    }
    return null;
  }
}

// ---------------------------------------------------------------------------
// Driver.
// ---------------------------------------------------------------------------
const START = Date.now();
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const WALL_LIMIT_MS = 52000;
// Absolute deadline; settle() and the annealer check it periodically so the
// run always terminates inside the harness budget even if a work budget was
// miscalibrated. Deterministic work limits are the primary control and
// should bind long before this does.
let DEADLINE_MS = START + WALL_LIMIT_MS;

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function hashSeed(p: Puzzle, id: string): number {
  let s = 2166136261;
  const mix = (v: number): void => { s ^= v & 0xff; s = Math.imul(s, 16777619) >>> 0; };
  for (const ch of id) mix(ch.charCodeAt(0));
  for (const clue of p.rows) for (const b of clue) mix(b);
  for (const clue of p.cols) for (const b of clue) mix(b);
  return s >>> 0;
}

const ids = readdirSync(INPUT).sort();
const jobs: { id: string; p: Puzzle }[] = [];
for (const id of ids) {
  try {
    const p = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
    jobs.push({ id, p });
  } catch {
    // Unreadable instance: still write an empty answer below if possible.
  }
}
// Smallest area first so the easy points land early.
jobs.sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h);

for (const { id, p } of jobs) {
  const area = p.w * p.h;
  const grid = new Int8Array(area);
  let solved = false;
  // Deterministic work budget by size (line solves). Calibrated on Aurora:
  // the exact search is fast on small/medium puzzles; big ones get a bounded
  // share and the annealer gets the rest. Total target ~30 s for the set.
  const workLimit = area <= 600 ? 300000 : area <= 2600 ? 900000 : 150000;
  const solver = new Solver(p, workLimit);
  if (Date.now() - START < WALL_LIMIT_MS - 3000) {
    solved = solver.solve(grid);
  }
  if (process.env.MAKEFUN_DEBUG) {
    console.error(`[dbg] ${id} ${p.w}x${p.h} solved=${solved} work=${solver.work} unk=${countUnknown(grid)} t=${((Date.now() - START) / 1000).toFixed(1)}s`);
  }
  if (!solved && Date.now() - START < WALL_LIMIT_MS - 3000) {
    // Annealing fallback, deterministic move budget by size.
    const annealer = new Annealer(p, hashSeed(p, id));
    const best = { grid: grid.slice(), cost: Infinity };
    // Seed the annealer's best with the partial grid's cost is not directly
    // meaningful (unknowns count as empty); just track SA's own best.
    const moves = area <= 2600 ? 200000 : 300000;
    const res = annealer.run(grid, moves, best);
    if (res) {
      grid.set(res);
      solved = true;
    } else if (best.cost < Infinity) {
      // Keep the partial exact grid (unknowns as '.'); the SA best grid is
      // only used if it actually solved, since a wrong full grid scores 0
      // exactly like the partial one.
    }
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(p, grid));
}
