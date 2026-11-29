// Rubik's cube solver, written from scratch for rubiks-cube-solver-01.
// Method: Kociemba two-phase search over cubie coordinates, with pruning
// tables built at run time by breadth-first search (no tables are shipped
// and no outside code is used). The search budget is counted in nodes,
// never in wall-clock time, so two runs write identical bytes.
// v2: each total-length rung (19, then 18 / 20 / 21) runs on its own fresh
// node budget, so the ladder finds the two-phase optimum instead of
// spending the budget on the longest rungs first (see README).
// v3: the ladder now descends past 18 (19 -> 18 -> 17 -> ... while the
// best is above 14); v2 returned a 19-rung solution of length <= 18 at
// once and never tried shorter totals, missing i001's 16-move solution.
// An IDA* + pattern-database route was prototyped and measured out:
// with the phase-1 heuristic alone, 20M nodes find no 17-move solution
// for cubes where one is known to exist, so no IDA* variant ships here.
// Only Node built-ins are used.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ------------------------------------------------------------------ cube
// Faces U R F D L B. Corners URF UFL ULB UBR DFR DLF DBL DRB (0..7).
// Edges UR UF UL UB DR DF DL DB FR FL BL BR (0..11).
// A quarter turn is given as cubie images: at position i the cubie that
// was at QT.cp[i] arrives, with orientation QT.co[i] added (edges likewise).
const QT = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];
const FACES = 'URFDLB';
const MOVE_NAMES = [];
for (let f = 0; f < 6; f++) for (const s of ['', '2', "'"]) MOVE_NAMES.push(FACES[f] + s);
// move number m = face*3 + power (0 quarter, 1 half, 2 counter-quarter)
function applyQuarter(st, face) {
  const q = QT[face];
  const cp = st.cp, co = st.co, ep = st.ep, eo = st.eo;
  const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
  for (let i = 0; i < 8; i++) { ncp[i] = cp[q.cp[i]]; nco[i] = (co[q.cp[i]] + q.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { nep[i] = ep[q.ep[i]]; neo[i] = (eo[q.ep[i]] + q.eo[i]) % 2; }
  st.cp = ncp; st.co = nco; st.ep = nep; st.eo = neo;
}
function applyMove(st, m) {
  const face = (m / 3) | 0, times = (m % 3) + 1;
  for (let k = 0; k < times; k++) applyQuarter(st, face);
}
function solvedState() {
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
}

// Facelet string (Kociemba order U,R,F,D,L,B) -> cubie state.
const F = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [F('U', 9), F('R', 1), F('F', 3)], [F('U', 7), F('F', 1), F('L', 3)],
  [F('U', 1), F('L', 1), F('B', 3)], [F('U', 3), F('B', 1), F('R', 3)],
  [F('D', 3), F('F', 9), F('R', 7)], [F('D', 1), F('L', 9), F('F', 7)],
  [F('D', 7), F('B', 9), F('L', 7)], [F('D', 9), F('R', 9), F('B', 7)],
];
const EDGE_FACELET = [
  [F('U', 6), F('R', 2)], [F('U', 8), F('F', 2)], [F('U', 4), F('L', 2)], [F('U', 2), F('B', 2)],
  [F('D', 6), F('R', 8)], [F('D', 2), F('F', 8)], [F('D', 4), F('L', 8)], [F('D', 8), F('B', 8)],
  [F('F', 6), F('R', 4)], [F('F', 4), F('L', 6)], [F('B', 6), F('L', 4)], [F('B', 4), F('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
function fromFacelets(s) {
  if (!/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const st = solvedState();
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const a = s[CORNER_FACELET[i][ori]];
    const b = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const c = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === a && cc[1] === b && cc[2] === c);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j); st.cp[i] = j; st.co[i] = ori;
  }
  const seenE = new Set();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j); st.ep[i] = j; st.eo[i] = o;
  }
  return st;
}

// ------------------------------------------------------------------ combinatorics
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function cnk(n, k) {
  if (k < 0 || k > n) return 0;
  if (k > n - k) k = n - k;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
}
// Lehmer (factorial number system) index of a permutation of 0..n-1.
function permIndex(p) {
  let idx = 0;
  for (let i = 0; i < p.length; i++) {
    let c = 0;
    for (let j = i + 1; j < p.length; j++) if (p[j] < p[i]) c++;
    idx += c * FACT[p.length - 1 - i];
  }
  return idx;
}
function permFromIndex(idx, n) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (idx / f) | 0;
    idx -= q * f;
    out[i] = avail.splice(q, 1)[0];
  }
  return out;
}
function twistOf(co) {
  let idx = 0;
  for (let i = 0; i < 7; i++) idx = idx * 3 + co[i];
  return idx;
}
function twistToCo(idx) {
  const co = new Array(8).fill(0);
  let sum = 0;
  for (let i = 6; i >= 0; i--) { co[i] = idx % 3; sum += co[i]; idx = (idx / 3) | 0; }
  co[7] = (3 - (sum % 3)) % 3;
  return co;
}
function flipOf(eo) {
  let idx = 0;
  for (let i = 0; i < 11; i++) idx = idx * 2 + eo[i];
  return idx;
}
function flipToEo(idx) {
  const eo = new Array(12).fill(0);
  let sum = 0;
  for (let i = 10; i >= 0; i--) { eo[i] = idx % 2; sum += eo[i]; idx = (idx / 2) | 0; }
  eo[11] = sum % 2;
  return eo;
}
// Combination index of the sorted positions of the four middle-layer edges.
function sliceOf(ep) {
  const pos = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return cnk(pos[0], 1) + cnk(pos[1], 2) + cnk(pos[2], 3) + cnk(pos[3], 4);
}
const SLICE_SOLVED = 494; // positions 8,9,10,11
function sliceToEp(idx) {
  const pos = new Array(4);
  let rem = idx;
  for (let k = 3; k >= 0; k--) {
    let p = k;
    while (cnk(p + 1, k + 1) <= rem) p++;
    pos[k] = p;
    rem -= cnk(p, k + 1);
  }
  const ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
  const rest = [];
  for (let i = 0; i < 12; i++) if (!pos.includes(i)) rest.push(i);
  // middle edges 8..11 go to pos[], UD edges 0..7 to the rest, in order
  const out = new Array(12);
  for (let k = 0; k < 4; k++) out[pos[k]] = 8 + k;
  for (let k = 0; k < 8; k++) out[rest[k]] = k;
  return out;
}
function cpIndexOf(cp) { return permIndex(cp); }
function epUDIndexOf(ep) { return permIndex(ep.slice(0, 8)); }
function slicePermIndexOf(ep) { return permIndex(ep.slice(8).map((v) => v - 8)); }

// ------------------------------------------------------------------ move tables
// Build a coordinate move table: rep(v) builds a cube with that coordinate,
// apply move m, read the coordinate back.
function buildCoordTable(size, rep, read, nMoves, moveList) {
  const tab = new Uint16Array(size * nMoves);
  for (let v = 0; v < size; v++) {
    for (let j = 0; j < nMoves; j++) {
      const st = rep(v);
      applyMove(st, moveList[j]);
      tab[v * nMoves + j] = read(st);
    }
  }
  return tab;
}
const ALL18 = [];
for (let m = 0; m < 18; m++) ALL18.push(m);
// Phase-2 moves (the G1 subgroup generators): U,U2,U',D,D2,D',R2,F2,L2,B2
const G1 = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];

const twistMove = buildCoordTable(2187, (v) => { const s = solvedState(); s.co = twistToCo(v); return s; }, (s) => twistOf(s.co), 18, ALL18);
const flipMove = buildCoordTable(2048, (v) => { const s = solvedState(); s.eo = flipToEo(v); return s; }, (s) => flipOf(s.eo), 18, ALL18);
const sliceMove = buildCoordTable(495, (v) => { const s = solvedState(); s.ep = sliceToEp(v); return s; }, (s) => sliceOf(s.ep), 18, ALL18);
const cpMove10 = buildCoordTable(40320, (v) => { const s = solvedState(); s.cp = permFromIndex(v, 8); return s; }, (s) => cpIndexOf(s.cp), 10, G1);
const epMove10 = buildCoordTable(40320, (v) => { const s = solvedState(); const p = permFromIndex(v, 8); s.ep = p.concat([8, 9, 10, 11]); return s; }, (s) => epUDIndexOf(s.ep), 10, G1);
const spMove10 = buildCoordTable(24, (v) => { const s = solvedState(); const p = permFromIndex(v, 4); s.ep = [0, 1, 2, 3, 4, 5, 6, 7].concat(p.map((x) => x + 8)); return s; }, (s) => slicePermIndexOf(s.ep), 10, G1);

// ------------------------------------------------------------------ pruning tables (BFS, deterministic)
function bfsPrune(size, start, nMoves, next) {
  const depth = new Int8Array(size).fill(-1);
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  depth[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    const cur = queue[head++];
    const d = depth[cur];
    for (let j = 0; j < nMoves; j++) {
      const ns = next(cur, j);
      if (depth[ns] < 0) { depth[ns] = d + 1; queue[tail++] = ns; }
    }
  }
  return depth;
}
// Phase 1: (slice, flip) and (slice, twist)
const pruneSliceFlip = bfsPrune(495 * 2048, SLICE_SOLVED * 2048 + 0, 18, (cur, j) => {
  const sl = (cur / 2048) | 0, fl = cur % 2048;
  return sliceMove[sl * 18 + j] * 2048 + flipMove[fl * 18 + j];
});
const pruneSliceTwist = bfsPrune(495 * 2187, SLICE_SOLVED * 2187 + 0, 18, (cur, j) => {
  const sl = (cur / 2187) | 0, tw = cur % 2187;
  return sliceMove[sl * 18 + j] * 2187 + twistMove[tw * 18 + j];
});
// Phase 2: (slicePerm, cornerPerm) and (slicePerm, edgePerm), G1 moves only
const pruneSliceCP = bfsPrune(24 * 40320, 0, 10, (cur, j) => {
  const sp = (cur / 40320) | 0, cp = cur % 40320;
  return spMove10[sp * 10 + j] * 40320 + cpMove10[cp * 10 + j];
});
const pruneSliceEP = bfsPrune(24 * 40320, 0, 10, (cur, j) => {
  const sp = (cur / 40320) | 0, ep = cur % 40320;
  return spMove10[sp * 10 + j] * 40320 + epMove10[ep * 10 + j];
});

// ------------------------------------------------------------------ search
// The search state is six coordinates, all updated by table lookup:
// twist (2187), flip (2048), slice (495), corner perm (40320), UD-edge
// perm (40320) and slice perm (24). No arrays are allocated per node.
const INV = [];
for (let m = 0; m < 18; m++) {
  const face = (m / 3) | 0, pow = m % 3;
  INV.push(face * 3 + (pow === 0 ? 2 : pow === 2 ? 0 : 1));
}
// Fast in-place move application: the 18 moves as flat permutation tables,
// read once from applyMove on the solved cube (same multiplication rule).
const CPM = new Uint8Array(18 * 8), COD = new Uint8Array(18 * 8);
const EPM = new Uint8Array(18 * 12), EOD = new Uint8Array(18 * 12);
for (let m = 0; m < 18; m++) {
  const s0 = solvedState();
  applyMove(s0, m);
  for (let i = 0; i < 8; i++) { CPM[m * 8 + i] = s0.cp[i]; COD[m * 8 + i] = s0.co[i]; }
  for (let i = 0; i < 12; i++) { EPM[m * 12 + i] = s0.ep[i]; EOD[m * 12 + i] = s0.eo[i]; }
}
const TMP_C = new Array(8), TMP_CO = new Array(8), TMP_E = new Array(12), TMP_EO = new Array(12);
function applyFast(st, m) {
  const cp = st.cp, co = st.co, ep = st.ep, eo = st.eo;
  const o = m * 8, q = m * 12;
  for (let i = 0; i < 8; i++) { TMP_C[i] = cp[CPM[o + i]]; TMP_CO[i] = (co[CPM[o + i]] + COD[o + i]) % 3; }
  for (let i = 0; i < 12; i++) { TMP_E[i] = ep[EPM[q + i]]; TMP_EO[i] = (eo[EPM[q + i]] + EOD[q + i]) % 2; }
  for (let i = 0; i < 8; i++) { cp[i] = TMP_C[i]; co[i] = TMP_CO[i]; }
  for (let i = 0; i < 12; i++) { ep[i] = TMP_E[i]; eo[i] = TMP_EO[i]; }
}

function h1c(tw, fl, sl) {
  const a = pruneSliceFlip[sl * 2048 + fl];
  const b = pruneSliceTwist[sl * 2187 + tw];
  return a > b ? a : b;
}
function h2c(cp, ep, sp) {
  const a = pruneSliceCP[sp * 40320 + cp];
  const b = pruneSliceEP[sp * 40320 + ep];
  return a > b ? a : b;
}

// Opposite-face pairs, for move-order pruning: after face f, a move of the
// opposite face is only tried when its face number is larger (U before D,
// R before L, F before B), since the two orders reach the same cube.
const OPP = [3, 4, 5, 0, 1, 2];
let nodes = 0;
let nodeLimit = 0;
let aborted = false;
let g1nodes = 0;

const path1 = new Array(24);
const path2 = new Array(24);

// Phase-2 depth-first search over G1 moves, children ordered by their
// phase-2 heuristic (lowest first). Per-depth scratch lists avoid
// allocating on every node.
const KIDS2 = Array.from({ length: 25 }, () => []);
function dfs2(cp, ep, sp, depth, limit, prevFace) {
  if (cp === 0 && ep === 0 && sp === 0) return depth;
  if (depth === limit) return -1;
  if (depth + h2c(cp, ep, sp) > limit) return -1;
  const kids = KIDS2[depth];
  kids.length = 0;
  for (let j = 0; j < 10; j++) {
    const m = G1[j];
    const face = (m / 3) | 0;
    if (face === prevFace) continue;
    if (prevFace >= 0 && OPP[face] === prevFace && face < prevFace) continue;
    const ncp = cpMove10[cp * 10 + j], nep = epMove10[ep * 10 + j], nsp = spMove10[sp * 10 + j];
    const nh = h2c(ncp, nep, nsp);
    if (depth + 1 + nh > limit) continue;
    kids.push([nh, j, ncp, nep, nsp]);
  }
  kids.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  for (let k = 0; k < kids.length; k++) {
    const kid = kids[k];
    if (++nodes > nodeLimit) { aborted = true; return -1; }
    path2[depth] = G1[kid[1]];
    const r = dfs2(kid[2], kid[3], kid[4], depth + 1, limit, (G1[kid[1]] / 3) | 0);
    if (r >= 0 || aborted) return r;
  }
  return -1;
}

// Phase-1 depth-first search on the cubie state (mutated in place, undone
// with the inverse move); twist/flip/slice are carried as coordinates and
// updated by table lookup. At every node that already lies in G1
// (twist/flip solved, slice home) a phase-2 completion is tried, with its
// coordinates read from the state there.
const KIDS1 = Array.from({ length: 25 }, () => []);
function dfs1(st, tw, fl, sl, depth, limit, totalLimit, prevFace) {
  if (aborted) return null;
  if (tw === 0 && fl === 0 && sl === SLICE_SOLVED && depth > 0) {
    g1nodes++;
    const cp = cpIndexOf(st.cp), ep = epUDIndexOf(st.ep), sp = slicePermIndexOf(st.ep);
    const rest = totalLimit - depth;
    if (rest >= h2c(cp, ep, sp)) {
      const got = dfs2(cp, ep, sp, 0, rest, -1);
      if (got >= 0) return path1.slice(0, depth).concat(path2.slice(0, got));
      if (aborted) return null;
    }
  }
  if (depth === limit) return null;
  if (depth + h1c(tw, fl, sl) > limit) return null;
  const kids = KIDS1[depth];
  kids.length = 0;
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (face === prevFace) continue;
    if (prevFace >= 0 && OPP[face] === prevFace && face < prevFace) continue;
    const ntw = twistMove[tw * 18 + m], nfl = flipMove[fl * 18 + m], nsl = sliceMove[sl * 18 + m];
    const nh = h1c(ntw, nfl, nsl);
    if (depth + 1 + nh > limit) continue;
    kids.push([nh, m, ntw, nfl, nsl]);
  }
  kids.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  for (let k = 0; k < kids.length; k++) {
    const kid = kids[k];
    if (++nodes > nodeLimit) { aborted = true; return null; }
    path1[depth] = kid[1];
    applyFast(st, kid[1]);
    const r = dfs1(st, kid[2], kid[3], kid[4], depth + 1, limit, totalLimit, (kid[1] / 3) | 0);
    applyFast(st, INV[kid[1]]);
    if (r !== null || aborted) return r;
  }
  return null;
}

// One rung of the ladder: a complete decision procedure for "is there a
// two-phase solution of at most `total` moves (phase 1 depth at most 12)?"
// It runs on a FRESH node budget of its own.
function searchTotal(start, total, budget) {
  const tw0 = twistOf(start.co), fl0 = flipOf(start.eo), sl0 = sliceOf(start.ep);
  nodes = 0; nodeLimit = budget; aborted = false; g1nodes = 0;
  const st = { cp: start.cp.slice(), co: start.co.slice(), ep: start.ep.slice(), eo: start.eo.slice() };
  return dfs1(st, tw0, fl0, sl0, 0, Math.min(total, 12), total, -1);
}

// Node budgets (counted in nodes, never in wall-clock time, so two runs
// on the same set write identical bytes).
const NODES_FIRST = 2000000; // first rung (19) and the 20/21 fallback rungs
const NODES_DESC = 1500000; // each descending rung (1.18M sufficed on practice)
const NODES_LADDER_CAP = 5000000; // cumulative ladder cap per cube
const NODES_FALLBACK = 1000000; // reserve kept for the fallback search
let cubeUsed = 0; // nodes spent by the ladder on the current cube

function solveOne(start) {
  // v3 ladder (fixes a v2 early-return flaw: v2 returned a 19-rung
  // solution of length <= 18 at once and never tried 17, 16, ...; the
  // 17-rung finds a 16-move solution for i001). Each rung is a complete
  // decision procedure on its own fresh budget; a rung that exhausts
  // proves no such solution exists, a rung that aborts just moves on.
  // Descend while the best is above 14 (at or under par scores 1000
  // already, par >= 14, so shorter gains nothing).
  cubeUsed = 0;
  const run = (total, want) => {
    const left = NODES_LADDER_CAP - cubeUsed;
    if (left <= 0) return { moves: null, outcome: 'abort' };
    const b = want < left ? want : left;
    const m = searchTotal(start, total, b);
    cubeUsed += nodes;
    if (m !== null) return { moves: m, outcome: 'found' };
    return { moves: null, outcome: aborted ? 'abort' : 'exhaust' };
  };
  const r19 = run(19, NODES_FIRST);
  if (r19.outcome === 'found') {
    let best = r19.moves;
    while (best.length > 14) {
      const d = run(best.length - 1, NODES_DESC);
      if (d.outcome !== 'found') break; // exhaust: proven optimal; abort: keep best
      best = d.moves;
    }
    return best;
  }
  // No two-phase solution of <= 19 (exhaust) or the rung aborted: try 20, 21.
  const r20 = run(20, NODES_FIRST);
  if (r20.outcome === 'found') return r20.moves;
  const r21 = run(21, NODES_FIRST);
  if (r21.outcome === 'found') return r21.moves;
  return null;
}

// Fallback: a plain first-solution search with a longer ladder, used only
// when the main ladder found nothing within budget. Draws on the reserve
// kept back from the ladder cap, so the whole cube stays node-bounded.
function solveFallback(start, budget) {
  const tw0 = twistOf(start.co), fl0 = flipOf(start.eo), sl0 = sliceOf(start.ep);
  let left = budget;
  for (const total of [24, 23]) {
    if (left <= 0) break;
    nodes = 0; nodeLimit = left;
    aborted = false; g1nodes = 0;
    const st = { cp: start.cp.slice(), co: start.co.slice(), ep: start.ep.slice(), eo: start.eo.slice() };
    const r = dfs1(st, tw0, fl0, sl0, 0, 12, total, -1);
    left -= nodes;
    if (r !== null) return r;
    if (aborted) break;
  }
  return null;
}

// Apply a move list to a copy of a cube and report whether it is solved.
// A cheap safety net: the search is exact, but a wrong path must never be
// written out when the fallback could still find a right one.
function solves(start, moves) {
  const st = { cp: start.cp.slice(), co: start.co.slice(), ep: start.ep.slice(), eo: start.eo.slice() };
  for (const m of moves) applyMove(st, m);
  return st.cp.every((v, i) => v === i) && st.co.every((v) => v === 0) &&
    st.ep.every((v, i) => v === i) && st.eo.every((v) => v === 0);
}

// ------------------------------------------------------------------ driver
// Node budgets are fixed here, never read from the environment or the
// clock, so two runs on the same set write identical bytes.
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const cube = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
  let moves = solveOne(cube);
  if (moves === null || !solves(cube, moves)) moves = solveFallback(cube, NODES_FALLBACK);
  if (moves === null || !solves(cube, moves)) throw new Error(`${id}: no solution within node budget`);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map((m) => MOVE_NAMES[m]).join(' ') + '\n');
}
