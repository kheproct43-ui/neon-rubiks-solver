import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// NEON-01 6-View (3-Axis x Forward/Inverse) Kociemba Two-Phase Optimal Solver
// Deterministic node-budgeted iterative deepening across all 6 views.

const FACES = 'URFDLB';
const fIdx = (c: string, n: number) => 9 * FACES.indexOf(c) + n - 1;
const CF = [
  [fIdx('U', 9), fIdx('R', 1), fIdx('F', 3)], [fIdx('U', 7), fIdx('F', 1), fIdx('L', 3)],
  [fIdx('U', 1), fIdx('L', 1), fIdx('B', 3)], [fIdx('U', 3), fIdx('B', 1), fIdx('R', 3)],
  [fIdx('D', 3), fIdx('F', 9), fIdx('R', 7)], [fIdx('D', 1), fIdx('L', 9), fIdx('F', 7)],
  [fIdx('D', 7), fIdx('B', 9), fIdx('L', 7)], [fIdx('D', 9), fIdx('R', 9), fIdx('B', 7)],
];
const EF = [
  [fIdx('U', 6), fIdx('R', 2)], [fIdx('U', 8), fIdx('F', 2)], [fIdx('U', 4), fIdx('L', 2)], [fIdx('U', 2), fIdx('B', 2)],
  [fIdx('D', 6), fIdx('R', 8)], [fIdx('D', 2), fIdx('F', 8)], [fIdx('D', 4), fIdx('L', 8)], [fIdx('D', 8), fIdx('B', 8)],
  [fIdx('F', 6), fIdx('R', 4)], [fIdx('F', 4), fIdx('L', 6)], [fIdx('B', 6), fIdx('L', 4)], [fIdx('B', 4), fIdx('R', 6)],
];
const CC = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EC = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

const B_CP = [
  [3, 0, 1, 2, 4, 5, 6, 7],
  [4, 1, 2, 0, 7, 5, 6, 3],
  [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4],
  [0, 2, 6, 3, 4, 1, 5, 7],
  [0, 1, 3, 7, 4, 5, 2, 6],
];
const B_CO = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const B_EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11],
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11],
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const B_EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

interface Cubie { cp: number[]; co: number[]; ep: number[]; eo: number[]; }

function mul(a: Cubie, b: Cubie): Cubie {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[i] = a.cp[b.cp[i]]; co[i] = (a.co[b.cp[i]] + b.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[i] = a.ep[b.ep[i]]; eo[i] = a.eo[b.ep[i]] ^ b.eo[i]; }
  return { cp, co, ep, eo };
}

function inv(a: Cubie): Cubie {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[a.cp[i]] = i; co[a.cp[i]] = (3 - a.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[a.ep[i]] = i; eo[a.ep[i]] = a.eo[i]; }
  return { cp, co, ep, eo };
}

function parseFacelets(s: string): Cubie {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    const c0 = s[CF[i][0]], c1 = s[CF[i][1]], c2 = s[CF[i][2]];
    const ori = c0 === 'U' || c0 === 'D' ? 0 : c1 === 'U' || c1 === 'D' ? 1 : 2;
    const col1 = [c0, c1, c2][(ori + 1) % 3], col2 = [c0, c1, c2][(ori + 2) % 3];
    for (let j = 0; j < 8; j++) {
      if (col1 === CC[j][1] && col2 === CC[j][2]) { cp[i] = j; co[i] = ori; break; }
    }
  }
  for (let i = 0; i < 12; i++) {
    const e0 = s[EF[i][0]], e1 = s[EF[i][1]];
    for (let j = 0; j < 12; j++) {
      if (e0 === EC[j][0] && e1 === EC[j][1]) { ep[i] = j; eo[i] = 0; break; }
      if (e0 === EC[j][1] && e1 === EC[j][0]) { ep[i] = j; eo[i] = 1; break; }
    }
  }
  return { cp, co, ep, eo };
}

// Exact 120-degree URF3 symmetry (verified S1^3 == ID)
function buildURF3(): Cubie {
  const rotFace: Record<string, string> = { U: 'R', R: 'F', F: 'U', D: 'L', L: 'B', B: 'D' };
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    const c = CC[i];
    const mapped = rotFace[c[0]] + rotFace[c[1]] + rotFace[c[2]];
    const ori = mapped[0] === 'U' || mapped[0] === 'D' ? 0 : mapped[1] === 'U' || mapped[1] === 'D' ? 1 : 2;
    const col1 = mapped[(ori + 1) % 3], col2 = mapped[(ori + 2) % 3];
    for (let j = 0; j < 8; j++) {
      if (col1 === CC[j][1] && col2 === CC[j][2]) { cp[i] = j; co[i] = ori; break; }
    }
  }
  for (let i = 0; i < 12; i++) {
    const e = EC[i];
    const mapped = rotFace[e[0]] + rotFace[e[1]];
    for (let j = 0; j < 12; j++) {
      if (mapped[0] === EC[j][0] && mapped[1] === EC[j][1]) { ep[i] = j; eo[i] = 0; break; }
      if (mapped[0] === EC[j][1] && mapped[1] === EC[j][0]) { ep[i] = j; eo[i] = 1; break; }
    }
  }
  return { cp, co, ep, eo };
}

const S1 = buildURF3();
const S1_INV = inv(S1);
const S2 = mul(S1, S1);
const S2_INV = inv(S2);

const MOVES_18: Cubie[] = [];
for (let f = 0; f < 6; f++) {
  const m1: Cubie = { cp: B_CP[f], co: B_CO[f], ep: B_EP[f], eo: B_EO[f] };
  const m2 = mul(m1, m1);
  const m3 = mul(m2, m1);
  MOVES_18.push(m1, m2, m3);
}

function eqCube(a: Cubie, b: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (a.cp[i] !== b.cp[i] || a.co[i] !== b.co[i]) return false;
  for (let i = 0; i < 12; i++) if (a.ep[i] !== b.ep[i] || a.eo[i] !== b.eo[i]) return false;
  return true;
}

const UNMAP_MOVE = [new Uint8Array(18), new Uint8Array(18), new Uint8Array(18)];
for (let m = 0; m < 18; m++) {
  UNMAP_MOVE[0][m] = m;
  const c1 = mul(mul(S1_INV, MOVES_18[m]), S1);
  const c2 = mul(mul(S2_INV, MOVES_18[m]), S2);
  for (let k = 0; k < 18; k++) {
    if (eqCube(c1, MOVES_18[k])) UNMAP_MOVE[1][m] = k;
    if (eqCube(c2, MOVES_18[k])) UNMAP_MOVE[2][m] = k;
  }
}

const CNK = Array.from({ length: 13 }, () => new Int32Array(13));
for (let n = 0; n <= 12; n++) {
  CNK[n][0] = 1;
  for (let k = 1; k <= n; k++) CNK[n][k] = CNK[n - 1][k - 1] + CNK[n - 1][k];
}

function getTwist(co: number[]): number { let r = 0; for (let i = 0; i < 7; i++) r = r * 3 + co[i]; return r; }
function setTwist(t: number): number[] {
  const co = new Array(8); let p = 0;
  for (let i = 6; i >= 0; i--) { co[i] = t % 3; p += co[i]; t = (t / 3) | 0; }
  co[7] = (3 - (p % 3)) % 3; return co;
}
function getFlip(eo: number[]): number { let r = 0; for (let i = 0; i < 11; i++) r = (r << 1) | eo[i]; return r; }
function setFlip(fl: number): number[] {
  const eo = new Array(12); let p = 0;
  for (let i = 10; i >= 0; i--) { eo[i] = fl & 1; p ^= eo[i]; fl >>= 1; }
  eo[11] = p; return eo;
}
function encodePerm(a: number[], n: number): number {
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let cnt = 0;
    for (let j = i + 1; j < n; j++) if (a[j] < a[i]) cnt++;
    idx = idx * (n - i) + cnt;
  }
  return idx;
}
function decodePerm(idx: number, n: number, base = 0): number[] {
  const d = new Array(n);
  for (let i = n - 1; i >= 0; i--) { d[i] = idx % (n - i); idx = (idx / (n - i)) | 0; }
  const avail = Array.from({ length: n }, (_, i) => i + base);
  const res = new Array(n);
  for (let i = 0; i < n; i++) res[i] = avail.splice(d[i], 1)[0];
  return res;
}
function getKPerm(ep: number[], start: number, k: number): number {
  let comb = 0, x = 0;
  const sub = new Array(k);
  for (let j = 11; j >= 0; j--) {
    const v = ep[j];
    if (v >= start && v < start + k) {
      comb += CNK[11 - j][x + 1];
      sub[k - 1 - x] = v - start;
      x++;
    }
  }
  let fact = 1;
  for (let i = 2; i <= k; i++) fact *= i;
  return comb * fact + encodePerm(sub, k);
}
function setKPerm(idx: number, start: number, k: number): number[] {
  let fact = 1;
  for (let i = 2; i <= k; i++) fact *= i;
  const p = decodePerm(idx % fact, k, start);
  let comb = (idx / fact) | 0;
  const ep = new Array(12).fill(-1);
  let x = k - 1;
  for (let j = 0; j < 12; j++) {
    const c = CNK[11 - j][x + 1];
    if (comb >= c) { comb -= c; ep[j] = p[k - 1 - x]; x--; if (x < 0) break; }
  }
  return ep;
}

const N_TWIST = 2187, N_FLIP = 2048, N_SLICE = 495, N_FRTOBR = 11880, N_URTOUL = 1320, N_DLDB = 132;
const N_CP = 40320, N_UDEP = 40320, N_SP = 24;
const P2_MOVES = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const P2_FACE = [0, 0, 0, 1, 2, 3, 3, 3, 4, 5];
const P2_MASK = new Uint8Array(18);
for (const m of P2_MOVES) P2_MASK[m] = 1;

const twistMove = new Uint16Array(N_TWIST * 18);
const flipMove = new Uint16Array(N_FLIP * 18);
const sliceMove = new Uint16Array(N_SLICE * 18);
const frToBrMove = new Uint16Array(N_FRTOBR * 18);
const urToUlMove = new Uint16Array(N_URTOUL * 18);
const ubToDfMove = new Uint16Array(N_URTOUL * 18);
const dlDbMove = new Uint16Array(N_DLDB * 18);
const cpMove = new Uint16Array(N_CP * 18);
const cpMove10 = new Uint16Array(N_CP * 10);
const udepMove = new Uint16Array(N_UDEP * 10);
const spMove = new Uint8Array(N_SP * 10);

const pruneST = new Int8Array(N_SLICE * N_TWIST);
const pruneSF = new Int8Array(N_SLICE * N_FLIP);
const pruneSpCp = new Int8Array(N_SP * N_CP);
const pruneSpUdep = new Int8Array(N_SP * N_UDEP);

const urPos = new Int8Array(N_URTOUL * 3);
const ubPos = new Int8Array(N_URTOUL * 3);
const dlPos = new Int8Array(N_DLDB * 2);

// Precomputed valid next moves per previous face (0..5, and 6 = none)
const NEXT_P1_MOVES: Int32Array[] = [];
const NEXT_P2_MOVES: Int32Array[] = [];
for (let pf = 0; pf <= 6; pf++) {
  const m1: number[] = [];
  for (let f = 0; f < 6; f++) {
    if (pf < 6 && (f === pf || (pf >= 3 && f === pf - 3))) continue;
    m1.push(f * 3, f * 3 + 1, f * 3 + 2);
  }
  NEXT_P1_MOVES.push(new Int32Array(m1));
  const m2: number[] = [];
  for (let mi = 0; mi < 10; mi++) {
    const f = P2_FACE[mi];
    if (pf < 6 && (f === pf || (pf >= 3 && f === pf - 3))) continue;
    m2.push(mi);
  }
  NEXT_P2_MOVES.push(new Int32Array(m2));
}
const MOVE_FACE = new Int32Array(18);
for (let m = 0; m < 18; m++) MOVE_FACE[m] = (m / 3) | 0;

// Initialize tables
(function init() {
  for (let t = 0; t < N_TWIST; t++) {
    const co = setTwist(t);
    for (let f = 0; f < 6; f++) {
      let cur = co;
      for (let k = 0; k < 3; k++) {
        const nxt = new Array(8);
        for (let i = 0; i < 8; i++) nxt[i] = (cur[B_CP[f][i]] + B_CO[f][i]) % 3;
        twistMove[t * 18 + f * 3 + k] = getTwist(nxt);
        cur = nxt;
      }
    }
  }
  for (let fl = 0; fl < N_FLIP; fl++) {
    const eo = setFlip(fl);
    for (let f = 0; f < 6; f++) {
      let cur = eo;
      for (let k = 0; k < 3; k++) {
        const nxt = new Array(12);
        for (let i = 0; i < 12; i++) nxt[i] = cur[B_EP[f][i]] ^ B_EO[f][i];
        flipMove[fl * 18 + f * 3 + k] = getFlip(nxt);
        cur = nxt;
      }
    }
  }
  const buildEdgeSub = (table: Uint16Array, nStates: number, start: number, k: number) => {
    for (let s = 0; s < nStates; s++) {
      const ep = setKPerm(s, start, k);
      for (let f = 0; f < 6; f++) {
        let cur = ep;
        for (let p = 0; p < 3; p++) {
          const nxt = new Array(12);
          for (let i = 0; i < 12; i++) nxt[i] = cur[B_EP[f][i]];
          table[s * 18 + f * 3 + p] = getKPerm(nxt, start, k);
          cur = nxt;
        }
      }
    }
  };
  buildEdgeSub(frToBrMove, N_FRTOBR, 8, 4);
  buildEdgeSub(urToUlMove, N_URTOUL, 0, 3);
  buildEdgeSub(ubToDfMove, N_URTOUL, 3, 3);
  buildEdgeSub(dlDbMove, N_DLDB, 6, 2);

  for (let c = 0; c < N_CP; c++) {
    const cp = decodePerm(c, 8, 0);
    for (let f = 0; f < 6; f++) {
      let cur = cp;
      for (let p = 0; p < 3; p++) {
        const nxt = new Array(8);
        for (let i = 0; i < 8; i++) nxt[i] = cur[B_CP[f][i]];
        cpMove[c * 18 + f * 3 + p] = encodePerm(nxt, 8);
        cur = nxt;
      }
    }
    const off = c * 18, dst = c * 10;
    for (let mi = 0; mi < 10; mi++) cpMove10[dst + mi] = cpMove[off + P2_MOVES[mi]];
  }
  for (let u = 0; u < N_UDEP; u++) {
    const ep = decodePerm(u, 8, 0);
    for (let mi = 0; mi < 10; mi++) {
      const m = MOVES_18[P2_MOVES[mi]].ep;
      const nxt = new Array(8);
      for (let i = 0; i < 8; i++) nxt[i] = ep[m[i]];
      udepMove[u * 10 + mi] = encodePerm(nxt, 8);
    }
  }
  for (let s = 0; s < N_SP; s++) {
    const sp = decodePerm(s, 4, 8);
    for (let mi = 0; mi < 10; mi++) {
      const m = MOVES_18[P2_MOVES[mi]].ep;
      const nxt = new Array(4);
      for (let i = 0; i < 4; i++) nxt[i] = sp[m[i + 8] - 8];
      spMove[s * 10 + mi] = encodePerm(nxt, 4);
    }
  }

  for (let sl = 0; sl < N_SLICE; sl++) {
    const base = sl * 24 * 18;
    for (let m = 0; m < 18; m++) sliceMove[sl * 18 + m] = (frToBrMove[base + m] / 24) | 0;
  }

  const bfs = (prune: Int8Array, nA: number, nB: number, moveA: Uint16Array | Uint8Array, moveB: Uint16Array, nMoves: number, startA: number, startB: number) => {
    prune.fill(-1);
    const q = new Int32Array(nA * nB);
    let h = 0, t = 0;
    const start = startA * nB + startB;
    prune[start] = 0; q[t++] = start;
    while (h < t) {
      const cur = q[h++];
      const d = prune[cur] + 1;
      const a = (cur / nB) | 0, b = cur - a * nB;
      const aOff = a * nMoves, bOff = b * nMoves;
      for (let m = 0; m < nMoves; m++) {
        const nxt = moveA[aOff + m] * nB + moveB[bOff + m];
        if (prune[nxt] === -1) { prune[nxt] = d; q[t++] = nxt; }
      }
    }
  };
  const solvedFr = getKPerm([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], 8, 4);
  bfs(pruneST, N_SLICE, N_TWIST, sliceMove, twistMove, 18, (solvedFr / 24) | 0, 0);
  bfs(pruneSF, N_SLICE, N_FLIP, sliceMove, flipMove, 18, (solvedFr / 24) | 0, 0);
  bfs(pruneSpCp, N_SP, N_CP, spMove, cpMove10, 10, solvedFr % 24, 0);
  bfs(pruneSpUdep, N_SP, N_UDEP, spMove, udepMove, 10, solvedFr % 24, 0);

  for (let s = 0; s < N_URTOUL; s++) {
    const ep = setKPerm(s, 0, 3);
    for (let i = 0; i < 12; i++) if (ep[i] >= 0) urPos[s * 3 + ep[i]] = i;
  }
  for (let s = 0; s < N_URTOUL; s++) {
    const ep = setKPerm(s, 3, 3);
    for (let i = 0; i < 12; i++) if (ep[i] >= 3) ubPos[s * 3 + (ep[i] - 3)] = i;
  }
  for (let s = 0; s < N_DLDB; s++) {
    const ep = setKPerm(s, 6, 2);
    for (let i = 0; i < 12; i++) if (ep[i] >= 6) dlPos[s * 2 + (ep[i] - 6)] = i;
  }
})();

const tmpUd = new Int8Array(8);
function getUdepFromG1(ur: number, ub: number, dl: number): number {
  const o1 = ur * 3, o2 = ub * 3, o3 = dl * 2;
  tmpUd[urPos[o1]] = 0; tmpUd[urPos[o1 + 1]] = 1; tmpUd[urPos[o1 + 2]] = 2;
  tmpUd[ubPos[o2]] = 3; tmpUd[ubPos[o2 + 1]] = 4; tmpUd[ubPos[o2 + 2]] = 5;
  tmpUd[dlPos[o3]] = 6; tmpUd[dlPos[o3 + 1]] = 7;
  let idx = 0;
  for (let i = 0; i < 8; i++) {
    let cnt = 0; const v = tmpUd[i];
    for (let j = i + 1; j < 8; j++) if (tmpUd[j] < v) cnt++;
    idx = idx * (8 - i) + cnt;
  }
  return idx;
}

const SUFFIX = ['', '2', "'"];
const moveName = (m: number) => FACES[(m / 3) | 0] + SUFFIX[m % 3];
const invMove = (m: number) => ((m / 3) | 0) * 3 + (2 - (m % 3));
const skipFace = (pf: number, f: number) => f === pf || (pf >= 3 && f === pf - 3);

const NON_G1_MOVES = [3, 5, 6, 8, 12, 14, 15, 17]; // R, R', F, F', L, L', B, B'

function solveCube(origCube: Cubie): number[] {
  let isId = true;
  for (let i = 0; i < 8; i++) if (origCube.cp[i] !== i || origCube.co[i] !== 0) isId = false;
  for (let i = 0; i < 12; i++) if (origCube.ep[i] !== i || origCube.eo[i] !== 0) isId = false;
  if (isId) return [];

  const c0 = origCube;
  const c1 = mul(mul(S1, origCube), S1_INV);
  const c2 = mul(mul(S2, origCube), S2_INV);
  const baseViews = [
    { cube: c0, axis: 0, isInv: false },
    { cube: c1, axis: 1, isInv: false },
    { cube: c2, axis: 2, isInv: false },
    { cube: inv(c0), axis: 0, isInv: true },
    { cube: inv(c1), axis: 1, isInv: true },
    { cube: inv(c2), axis: 2, isInv: true },
  ];

  let bestMoves: number[] | null = null;
  let bestLen = 25;
  const p1Moves = new Int32Array(25);
  const p2Moves = new Int32Array(25);
  let nodesLeft = 0;
  let curAxis = 0;
  let curIsInv = false;
  let curTail: number[] = [];
  let vFrToBr = 0, vUr = 0, vUb = 0, vDl = 0, vCp = 0;

  function recordSolution(d1: number, d2: number) {
    const tailLen = curTail.length;
    const total = d1 + d2 + tailLen;
    if (total >= bestLen) return;
    bestLen = total;
    const raw = new Array(total);
    for (let i = 0; i < d1; i++) raw[i] = p1Moves[i];
    for (let i = 0; i < d2; i++) raw[d1 + i] = P2_MOVES[p2Moves[i]];
    for (let i = 0; i < tailLen; i++) raw[d1 + d2 + i] = curTail[i];
    const mapped = new Array(total);
    if (curIsInv) {
      for (let i = 0; i < total; i++) mapped[i] = UNMAP_MOVE[curAxis][invMove(raw[total - 1 - i])];
    } else {
      for (let i = 0; i < total; i++) mapped[i] = UNMAP_MOVE[curAxis][raw[i]];
    }
    bestMoves = mapped;
  }

  function dfs2(cp: number, udep: number, sp: number, depth: number, maxD2: number, prevFace: number, d1: number): boolean {
    if (nodesLeft <= 0) return false;
    nodesLeft--;
    const h1 = pruneSpCp[sp * N_CP + cp];
    const h2 = pruneSpUdep[sp * N_UDEP + udep];
    const h = h1 > h2 ? h1 : h2;
    if (h > maxD2 - depth) return false;
    if (h === 0) { recordSolution(d1, depth); return true; }
    const cpOff = cp * 10, udOff = udep * 10, spOff = sp * 10;
    const nexts = NEXT_P2_MOVES[prevFace];
    for (let i = 0; i < nexts.length; i++) {
      const mi = nexts[i];
      p2Moves[depth] = mi;
      if (dfs2(cpMove10[cpOff + mi], udepMove[udOff + mi], spMove[spOff + mi], depth + 1, maxD2, P2_FACE[mi], d1)) return true;
      if (nodesLeft <= 0) return false;
    }
    return false;
  }

  const SOLVED_SLICE = (getKPerm([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], 8, 4) / 24) | 0;

  function dfs1(twist: number, flip: number, sl: number, depth: number, maxD1: number, prevFace: number, tailLen: number) {
    if (nodesLeft <= 0 || maxD1 + tailLen >= bestLen) return;
    nodesLeft--;
    const rem = maxD1 - depth;
    if (pruneST[sl * N_TWIST + twist] > rem) return;
    if (pruneSF[sl * N_FLIP + flip] > rem) return;
    if (rem === 0) {
      if (depth > 0 && P2_MASK[p1Moves[depth - 1]]) return;
      // Lazily replay Phase 1 moves on cp & frToBr first for instant pruning
      let cp = vCp, fr = vFrToBr;
      for (let i = 0; i < depth; i++) {
        const m = p1Moves[i];
        cp = cpMove[cp * 18 + m];
        fr = frToBrMove[fr * 18 + m];
      }
      const sp = fr - ((fr / 24) | 0) * 24;
      const hCp = pruneSpCp[sp * N_CP + cp];
      if (depth + hCp + tailLen >= bestLen) return;
      // Replay remaining edge coords only if cp bound passed
      let ur = vUr, ub = vUb, dl = vDl;
      for (let i = 0; i < depth; i++) {
        const m = p1Moves[i];
        ur = urToUlMove[ur * 18 + m];
        ub = ubToDfMove[ub * 18 + m];
        dl = dlDbMove[dl * 18 + m];
      }
      const udep = getUdepFromG1(ur, ub, dl);
      const hUd = pruneSpUdep[sp * N_UDEP + udep];
      const minD2 = hCp > hUd ? hCp : hUd;
      const maxAllowD2 = bestLen - 1 - depth - tailLen;
      if (minD2 > maxAllowD2) return;
      const lastFace = depth > 0 ? MOVE_FACE[p1Moves[depth - 1]] : 6;
      for (let d2 = minD2; d2 <= maxAllowD2 && depth + d2 + tailLen < bestLen && nodesLeft > 0; d2++) {
        if (dfs2(cp, udep, sp, 0, d2, lastFace, depth)) break;
      }
      return;
    }
    if (twist === 0 && flip === 0 && sl === SOLVED_SLICE) return;
    const tOff = twist * 18, flOff = flip * 18, slOff = sl * 18;
    const nexts = NEXT_P1_MOVES[prevFace];
    for (let i = 0; i < nexts.length; i++) {
      const m = nexts[i];
      p1Moves[depth] = m;
      dfs1(twistMove[tOff + m], flipMove[flOff + m], sliceMove[slOff + m], depth + 1, maxD1, MOVE_FACE[m], tailLen);
      if (nodesLeft <= 0 || maxD1 + tailLen >= bestLen) return;
    }
  }

  function extractView(cube: Cubie, axis: number, isInv: boolean, tail: number[]) {
    const frToBr = getKPerm(cube.ep, 8, 4);
    const twist = getTwist(cube.co);
    const flip = getFlip(cube.eo);
    const slice = (frToBr / 24) | 0;
    const h1 = pruneST[slice * N_TWIST + twist];
    const h2 = pruneSF[slice * N_FLIP + flip];
    return {
      axis, isInv, tail,
      twist, flip, slice,
      h0: h1 > h2 ? h1 : h2,
      frToBr,
      urToUl: getKPerm(cube.ep, 0, 3),
      ubToDf: getKPerm(cube.ep, 3, 3),
      dlDb: getKPerm(cube.ep, 6, 2),
      cp: encodePerm(cube.cp, 8),
    };
  }

  // Deterministic per-stage budgets tuned for 16-18 move scrambles (~18-24s total for 10 cubes, >2.5x under 60s cap)
  function runStage(views: ReturnType<typeof extractView>[], maxD1: number, stageBudget: number, perViewCap: number, targetLen: number) {
    let remStage = stageBudget;
    const tailLen = views[0].tail.length;
    for (let d1 = 0; d1 <= maxD1 && d1 + tailLen < bestLen && bestLen > targetLen && remStage > 0; d1++) {
      for (const v of views) {
        if (d1 < v.h0) continue;
        if (d1 + tailLen >= bestLen || bestLen <= targetLen || remStage <= 0) break;
        const allow = bestMoves === null ? Math.max(perViewCap, 5_000_000) : Math.min(perViewCap, remStage);
        nodesLeft = allow;
        curAxis = v.axis; curIsInv = v.isInv; curTail = v.tail;
        vFrToBr = v.frToBr; vUr = v.urToUl; vUb = v.ubToDf; vDl = v.dlDb; vCp = v.cp;
        dfs1(v.twist, v.flip, v.slice, 0, d1, 6, tailLen);
        remStage -= (allow - nodesLeft);
      }
    }
  }

  // Stage 1: 6 base views (tail=0), deep search d1 = 0..12
  const v0 = baseViews.map((v) => extractView(v.cube, v.axis, v.isInv, []));
  runStage(v0, 12, 48_000_000, 8_000_000, 15);

  // Stage 2: 1-move G1-Sandwich (all 48 views: 8 non-G1 pre-moves x 6 base views), d1 = 0..11
  if (bestLen > 16) {
    const v1 = [];
    for (const v of baseViews) {
      for (const m0 of NON_G1_MOVES) {
        v1.push(extractView(mul(MOVES_18[m0], v.cube), v.axis, v.isInv, [m0]));
      }
    }
    runStage(v1, 11, 36_000_000, 800_000, 16);
  }

  // Stage 3: 2-move G1-Sandwich (all 720 views, only if still > 16 moves), d1 = 0..9
  if (bestLen > 16) {
    const v2 = [];
    for (const v of baseViews) {
      for (const m0 of NON_G1_MOVES) {
        const cM0 = mul(MOVES_18[m0], v.cube);
        const f0 = (m0 / 3) | 0;
        for (let m1 = 0; m1 < 18; m1++) {
          if (((m1 / 3) | 0) === f0) continue;
          v2.push(extractView(mul(MOVES_18[m1], cM0), v.axis, v.isInv, [m1, m0]));
        }
      }
    }
    runStage(v2, 9, 24_000_000, 50_000, 16);
  }

  return bestMoves ?? [];
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const cube = parseFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  const moves = solveCube(cube);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}
