import { Jacobi3x3, type Jacobi3x3Workspace, Mat3, Mat4, Quat, Vec3 } from '../math/index.js';

export interface CameraIntrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
}

export interface PnPSolverOptions {
  maxPoints?: number;
  maxIterations?: number;
  convergenceEps?: number;
  huberThresholdPx?: number;
}

export interface PnPResult {
  success: boolean;
  readonly rotation: Mat3;
  readonly quaternion: Quat;
  readonly translation: Vec3;
  readonly worldToCamera: Mat4;
  readonly cameraToWorld: Mat4;
  readonly reprojectionRmsePx: number;
  /** Single-element `Float64Array` view of `reprojectionRmsePx` for zero-alloc cross-module reads. */
  readonly metrics: Float64Array;
  iterations: number;
}

const O_J0 = 0;
const O_J1 = 6;
const O_JTE = 12;
const O_D6 = 18;
const O_CAM = 24; // [fx, fy, cx, cy, huber, costOut, bestErr, c0x, c0y, c0z, scale]
const O_W = 35;
const O_RMSE = 36;
const O_SK = 37; // 3 floats
const O_A6 = 40;
const O_JTJ = 76;
const O_DW = 112;
const O_RX = 118;
const O_RY = 130;
const O_C1 = 142;
const O_EIG = 154;
const O_G = 166;
const O_V = 310;
const O_AL = 454;

interface PnPCtx {
  readonly j3: Jacobi3x3Workspace;
  readonly m: Mat3[]; // 0:cov/B/H 1:candR 2:bestR 3:dR 4:nextR
  readonly v: Vec3[]; // 0:candT 1:bestT 2:omg 3:nextT
  readonly f: Float64Array;
  readonly nxy: number;
  readonly pc: number;
}

/**
 * Compact EPnP (`N=1` + planar DLT homography + Horn 4x4 alignment) and bounded SE(3)
 * analytical Levenberg-Marquardt optimizer. Zero heap allocations inside `solve()`.
 */
export class PnPSolver {
  readonly maxPoints: number;
  readonly result: PnPResult;
  private readonly c: Float64Array;
  private readonly x: PnPCtx;

  constructor(options: PnPSolverOptions = {}) {
    this.maxPoints = options.maxPoints ?? 128;
    const eps = options.convergenceEps ?? 1e-6;
    this.c = new Float64Array([options.maxIterations ?? 8, eps * eps, options.huberThresholdPx ?? 4.0]);
    const m: Mat3[] = [];
    for (let i = 0; i < 5; i++) m.push(Mat3.create());
    const v: Vec3[] = [];
    for (let i = 0; i < 4; i++) v.push(Vec3.create());
    const n = this.maxPoints;
    const f = new Float64Array(O_AL + n * 9);
    f[O_RMSE] = Infinity;
    this.x = {
      j3: Jacobi3x3.createWorkspace(),
      m,
      v,
      f,
      nxy: O_AL + n * 4,
      pc: O_AL + n * 6,
    };
    this.result = {
      success: false,
      rotation: Mat3.create(),
      quaternion: Quat.create(),
      translation: Vec3.create(),
      worldToCamera: Mat4.create(),
      cameraToWorld: Mat4.create(),
      get reprojectionRmsePx() { return f[O_RMSE]; },
      metrics: f.subarray(O_RMSE, O_RMSE + 1),
      iterations: 0,
    };
  }

  solve(
    points3D: Float32Array,
    points2D: Float32Array,
    intrinsics: CameraIntrinsics,
    count = Math.min(Math.floor(points3D.length / 3), Math.floor(points2D.length / 2)),
    initialR?: Mat3,
    initialT?: Vec3,
  ): PnPResult {
    return solvePnP(
      this.x,
      this.c,
      this.result,
      points3D,
      points2D,
      intrinsics,
      count < this.maxPoints ? count : this.maxPoints,
      initialR,
      initialT,
    );
  }
}

function solvePnP(
  s: PnPCtx, cfg: Float64Array, res: PnPResult, p3: Float32Array, p2: Float32Array,
  k: CameraIntrinsics, n: number, initR?: Mat3, initT?: Vec3,
): PnPResult {
  const f = s.f;
  res.success = false; f[O_RMSE] = Infinity; res.iterations = 0;
  const fx = k.fx, fy = k.fy, cx = k.cx, cy = k.cy;
  if (n < 4 || fx <= 0 || fy <= 0) return res;

  f[O_CAM] = fx; f[O_CAM + 1] = fy; f[O_CAM + 2] = cx; f[O_CAM + 3] = cy; f[O_CAM + 4] = cfg[2];

  const cov = s.m[0], candR = s.m[1], bestR = s.m[2], dR = s.m[3], nextR = s.m[4];
  const candT = s.v[0], bestT = s.v[1], omg = s.v[2], nextT = s.v[3];

  let c0x = 0, c0y = 0, c0z = 0;
  for (let i = 0; i < n; i++) {
    const o3 = i * 3, o2 = i << 1;
    c0x += p3[o3]; c0y += p3[o3 + 1]; c0z += p3[o3 + 2];
    f[s.nxy + o2] = (p2[o2] - cx) / fx;
    f[s.nxy + o2 + 1] = (p2[o2 + 1] - cy) / fy;
  }
  const invN = 1 / n;
  c0x *= invN; c0y *= invN; c0z *= invN;
  f[O_CAM + 7] = c0x; f[O_CAM + 8] = c0y; f[O_CAM + 9] = c0z;

  Mat3.zero(cov);
  for (let i = 0; i < n; i++) {
    const o3 = i * 3;
    omg[0] = p3[o3] - c0x; omg[1] = p3[o3 + 1] - c0y; omg[2] = p3[o3 + 2] - c0z;
    Mat3.addOuterProduct(cov, omg, omg);
  }
  for (let i = 0; i < 9; i++) cov[i] *= invN;

  Jacobi3x3.solve(s.j3, cov);
  const l0 = s.j3.eigenvalues[0], l2 = s.j3.eigenvalues[2], minL = Math.max(l0, 1) * 1e-4;
  if (!(l0 >= 0)) return res;
  const ev = s.j3.eigenvectors;
  for (let i = 0; i < 3; i++) {
    const lv = s.j3.eigenvalues[i], sq = lv > minL ? lv : minL;
    f[O_DW + i] = sq;
    f[O_SK + i] = 1 / Math.sqrt(sq);
  }
  f[O_DW + 3] = f[O_DW] + f[O_DW + 1];
  f[O_DW + 4] = f[O_DW] + f[O_DW + 2];
  f[O_DW + 5] = f[O_DW + 1] + f[O_DW + 2];

  const sk0 = f[O_SK], sk1 = f[O_SK + 1], sk2 = f[O_SK + 2];
  for (let i = 0; i < n; i++) {
    const o3 = i * 3, ao = O_AL + (i << 2);
    const dx = p3[o3] - c0x, dy = p3[o3 + 1] - c0y, dz = p3[o3 + 2] - c0z;
    const a1 = (ev[0] * dx + ev[1] * dy + ev[2] * dz) * sk0;
    const a2 = (ev[3] * dx + ev[4] * dy + ev[5] * dz) * sk1;
    const a3 = (ev[6] * dx + ev[7] * dy + ev[8] * dz) * sk2;
    f[ao] = 1 - a1 - a2 - a3; f[ao + 1] = a1; f[ao + 2] = a2; f[ao + 3] = a3;
  }

  f[O_CAM + 6] = Infinity;
  if (initR && initT) pickBest(s, initR, initT, p3, p2, n);

  let hasCand = false;
  if (l2 <= Math.max(l0, 1e-9) * 1e-2) {
    f[O_CAM + 10] = Math.sqrt(l0 > 1e-6 ? l0 : 1);
    hasCand = tryPlanar(s, p3, n);
  } else {
    f.fill(0, O_G, O_G + 144);
    f.fill(0, O_RX, O_RX + 24);
    f[O_W] = 1;
    for (let i = 0; i < n; i++) {
      const ao = O_AL + (i << 2), no = s.nxy + (i << 1);
      const u = f[no], v = f[no + 1];
      for (let j = 0; j < 4; j++) {
        const a = f[ao + j], j3 = j * 3;
        f[O_RX + j3] = f[O_RY + j3 + 1] = a;
        f[O_RX + j3 + 2] = -a * u; f[O_RY + j3 + 2] = -a * v;
      }
      addGram(f, O_G, O_RX, O_RY, 12);
    }
    const m0 = solveMinEig(f, 12, 35);
    for (let r = 0; r < 12; r++) f[O_C1 + r] = f[O_V + r * 12 + m0];
    hasCand = tryN1(s, p3, n, res.quaternion);
  }
  if (hasCand) pickBest(s, candR, candT, p3, p2, n);
  if (!Number.isFinite(f[O_CAM + 6])) return res;

  Mat3.copy(candR, bestR); Vec3.copy(candT, bestT);
  evalCost(s, candR, candT, p3, p2, n, 2);
  let cost = f[O_CAM + 5], lam = 1e-3, iters = 0;
  const maxIter = cfg[0], epsSq = cfg[1];

  for (; iters < maxIter; iters++) {
    let ok = false, done = false;
    for (let tTry = 0; tTry < 4; tTry++) {
      f.copyWithin(O_A6, O_JTJ, O_JTJ + 36);
      for (let i = 0; i < 6; i++) {
        const d = O_A6 + i * 7;
        f[d] += lam * (f[d] > 1e-6 ? f[d] : 1) + 1e-8;
      }
      if (chol6(f)) {
        let stepSq = 0;
        for (let i = 0; i < 6; i++) stepSq += f[O_D6 + i] * f[O_D6 + i];
        for (let k = 0; k < 3; k++) { omg[k] = f[O_D6 + k]; nextT[k] = candT[k] + f[O_D6 + 3 + k]; }
        Mat3.orthonormalize(nextR, Mat3.mul(nextR, Mat3.expSO3(dR, omg), candR));
        if (evalCost(s, nextR, nextT, p3, p2, n, 1) && f[O_CAM + 5] < cost) {
          Mat3.copy(candR, nextR); Vec3.copy(candT, nextT);
          evalCost(s, candR, candT, p3, p2, n, 2);
          cost = f[O_CAM + 5];
          lam = lam > 1e-7 ? lam * 0.3 : 1e-7;
          ok = true;
          if (stepSq < epsSq) done = true;
          break;
        }
      }
      lam *= 10;
    }
    if (!ok) break;
    if (done) { iters++; break; }
  }

  Mat3.copy(res.rotation, candR);
  Vec3.copy(res.translation, candT);
  Quat.fromMat3(res.quaternion, res.rotation);
  Mat4.fromMat3Translation(res.worldToCamera, res.rotation, res.translation);
  Mat4.invertRigid(res.cameraToWorld, res.worldToCamera);
  f[O_RMSE] = evalCost(s, res.rotation, res.translation, p3, p2, n, 0) ? f[O_CAM + 5] : Infinity;
  res.iterations = iters;
  res.success = Number.isFinite(f[O_RMSE]);
  return res;
}

function tryN1(s: PnPCtx, pw: Float32Array, n: number, qOut: Quat): boolean {
  const f = s.f;
  let sumWC = 0, sumCC = 0;
  for (let a = 0, p = 0; a < 3; a++) {
    const oa = O_C1 + a * 3;
    for (let b = a + 1; b < 4; b++, p++) {
      const ob = O_C1 + b * 3;
      const dx = f[oa] - f[ob], dy = f[oa + 1] - f[ob + 1], dz = f[oa + 2] - f[ob + 2];
      const dcSq = dx * dx + dy * dy + dz * dz;
      sumWC += Math.sqrt(f[O_DW + p] * dcSq);
      sumCC += dcSq;
    }
  }
  if (sumCC <= 1e-18) return false;
  const beta = sumWC / sumCC;
  let zSum = 0;
  for (let i = 0; i < n; i++) {
    const ao = O_AL + (i << 2), po = s.pc + i * 3;
    let px = 0, py = 0, pz = 0;
    for (let j = 0; j < 4; j++) {
      const aj = f[ao + j] * beta, j3 = O_C1 + j * 3;
      px += aj * f[j3]; py += aj * f[j3 + 1]; pz += aj * f[j3 + 2];
    }
    f[po] = px; f[po + 1] = py; f[po + 2] = pz; zSum += pz;
  }
  if (zSum < 0) for (let i = 0; i < n * 3; i++) f[s.pc + i] = -f[s.pc + i];
  return hornAlign(s, pw, n, qOut);
}

function pickBest(s: PnPCtx, R: Mat3, T: Vec3, p3: Float32Array, p2: Float32Array, n: number): void {
  if (evalCost(s, R, T, p3, p2, n, 0) && s.f[O_CAM + 5] < s.f[O_CAM + 6]) {
    s.f[O_CAM + 6] = s.f[O_CAM + 5];
    Mat3.copy(s.m[2], R);
    Vec3.copy(s.v[1], T);
  }
}

function solveMinEig(f: Float64Array, dim: number, sweeps: number): number {
  symSq(f, O_G, dim);
  f.fill(0, O_V, O_V + dim * dim);
  for (let i = 0; i < dim; i++) f[O_V + i * dim + i] = 1;
  for (let sw = 0; sw < sweeps; sw++) {
    let maxOff = 0;
    for (let p = 0; p < dim; p++) {
      const po = O_G + p * dim;
      for (let q = p + 1; q < dim; q++) {
        const apq = f[po + q], aa = apq < 0 ? -apq : apq;
        if (aa > maxOff) maxOff = aa;
        if (aa <= 1e-13) continue;
        const qo = O_G + q * dim, tau = (f[qo + q] - f[po + p]) / (2 * apq);
        const t = (tau < 0 ? -1 : 1) / ((tau < 0 ? -tau : tau) + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t), s = t * c;
        f[po + p] -= t * apq; f[qo + q] += t * apq;
        f[po + q] = f[qo + p] = 0;
        for (let r = 0; r < dim; r++) {
          if (r !== p && r !== q) {
            const ro = O_G + r * dim, arp = f[ro + p], arq = f[ro + q];
            f[ro + p] = f[po + r] = c * arp - s * arq;
            f[ro + q] = f[qo + r] = s * arp + c * arq;
          }
          const vro = O_V + r * dim, vp = f[vro + p], vq = f[vro + q];
          f[vro + p] = c * vp - s * vq; f[vro + q] = s * vp + c * vq;
        }
      }
    }
    if (maxOff <= 1e-12) break;
  }
  let mc = 0;
  for (let i = 0; i < dim; i++) {
    f[O_EIG + i] = f[O_G + i * dim + i];
    if (f[O_EIG + i] < f[O_EIG + mc]) mc = i;
  }
  return mc;
}

function tryPlanar(s: PnPCtx, pw: Float32Array, n: number): boolean {
  const f = s.f, ev = s.j3.eigenvectors, scale = f[O_CAM + 10], invS = 1 / scale;
  const c0x = f[O_CAM + 7], c0y = f[O_CAM + 8], c0z = f[O_CAM + 9];
  const B = s.m[0], candR = s.m[1], candT = s.v[0];
  f.fill(0, O_G, O_G + 81);
  f.fill(0, O_RX, O_RX + 24);
  f[O_W] = 1;
  for (let i = 0; i < n; i++) {
    const o3 = i * 3, no = s.nxy + (i << 1);
    const dx = pw[o3] - c0x, dy = pw[o3 + 1] - c0y, dz = pw[o3 + 2] - c0z;
    const u = (ev[0] * dx + ev[1] * dy + ev[2] * dz) * invS, v = (ev[3] * dx + ev[4] * dy + ev[5] * dz) * invS;
    const nx = f[no], ny = f[no + 1];
    f[O_RX] = f[O_RY + 3] = -u; f[O_RX + 1] = f[O_RY + 4] = -v; f[O_RX + 2] = f[O_RY + 5] = -1;
    f[O_RX + 6] = nx * u; f[O_RX + 7] = nx * v; f[O_RX + 8] = nx;
    f[O_RY + 6] = ny * u; f[O_RY + 7] = ny * v; f[O_RY + 8] = ny;
    addGram(f, O_G, O_RX, O_RY, 9);
  }
  const r = O_V + solveMinEig(f, 9, 32);
  for (let k = 0; k < 3; k++) {
    const rk = r + k * 27;
    B[k] = f[rk]; B[k + 3] = f[rk + 9]; candT[k] = f[rk + 18];
  }
  const norm = 0.5 * (
    Math.sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]) +
    Math.sqrt(B[3] * B[3] + B[4] * B[4] + B[5] * B[5])
  );
  if (norm <= 1e-12) return false;

  const sc = (candT[2] < 0 ? -1 : 1) / norm, k0 = sc * scale;
  candT[0] *= k0; candT[1] *= k0; candT[2] *= k0;
  if (candT[2] <= 1e-6) return false;
  for (let k = 0; k < 6; k++) B[k] *= sc;
  Mat3.orthonormalize(B, B);
  Mat3.mulTransposeRight(candR, B, ev);
  candT[0] -= candR[0] * c0x + candR[3] * c0y + candR[6] * c0z;
  candT[1] -= candR[1] * c0x + candR[4] * c0y + candR[7] * c0z;
  candT[2] -= candR[2] * c0x + candR[5] * c0y + candR[8] * c0z;
  return true;
}

function hornAlign(s: PnPCtx, pw: Float32Array, n: number, qOut: Quat): boolean {
  const f = s.f, H = s.m[0], candR = s.m[1], candT = s.v[0], cw = s.v[2], cc = s.v[3], invN = 1 / n;
  let mwx = 0, mwy = 0, mwz = 0, mcx = 0, mcy = 0, mcz = 0;
  for (let i = 0; i < n; i++) {
    const o = i * 3, pco = s.pc + o;
    mwx += pw[o]; mwy += pw[o + 1]; mwz += pw[o + 2];
    mcx += f[pco]; mcy += f[pco + 1]; mcz += f[pco + 2];
  }
  mwx *= invN; mwy *= invN; mwz *= invN; mcx *= invN; mcy *= invN; mcz *= invN;

  Mat3.zero(H);
  for (let i = 0; i < n; i++) {
    const o = i * 3, pco = s.pc + o;
    cw[0] = pw[o] - mwx; cw[1] = pw[o + 1] - mwy; cw[2] = pw[o + 2] - mwz;
    cc[0] = f[pco] - mcx; cc[1] = f[pco + 1] - mcy; cc[2] = f[pco + 2] - mcz;
    Mat3.addOuterProduct(H, cw, cc);
  }
  // Negate Horn matrix so smallest eigenvalue of -N gives largest eigenvalue of +N
  f[O_G] = -(H[0] - H[4] - H[8]); f[O_G + 1] = -(H[3] + H[1]); f[O_G + 2] = -(H[6] + H[2]); f[O_G + 3] = -(H[7] - H[5]);
  f[O_G + 5] = -(-H[0] + H[4] - H[8]); f[O_G + 6] = -(H[7] + H[5]); f[O_G + 7] = -(H[2] - H[6]);
  f[O_G + 10] = -(-H[0] - H[4] + H[8]); f[O_G + 11] = -(H[3] - H[1]);
  f[O_G + 15] = -(H[0] + H[4] + H[8]);

  const mc = solveMinEig(f, 4, 24);
  for (let k = 0; k < 4; k++) qOut[k] = f[O_V + (k << 2) + mc];
  Quat.normalize(qOut, qOut);
  Mat3.fromQuat(candR, qOut);
  candT[0] = mcx - (candR[0] * mwx + candR[3] * mwy + candR[6] * mwz);
  candT[1] = mcy - (candR[1] * mwx + candR[4] * mwy + candR[7] * mwz);
  candT[2] = mcz - (candR[2] * mwx + candR[5] * mwy + candR[8] * mwz);
  return true;
}

function evalCost(s: PnPCtx, R: Mat3, t: Vec3, p3: Float32Array, p2: Float32Array, n: number, mode: 0 | 1 | 2): boolean {
  const f = s.f, fx = f[O_CAM], fy = f[O_CAM + 1], cx = f[O_CAM + 2], cy = f[O_CAM + 3], delta = f[O_CAM + 4];
  if (mode === 2) { f.fill(0, O_JTJ, O_JTJ + 36); f.fill(0, O_JTE, O_JTE + 6); }
  const r00 = R[0], r10 = R[1], r20 = R[2], r01 = R[3], r11 = R[4], r21 = R[5], r02 = R[6], r12 = R[7], r22 = R[8];
  const tx = t[0], ty = t[1], tz = t[2];
  let total = 0;

  for (let i = 0; i < n; i++) {
    const o3 = i * 3, o2 = i << 1, wx = p3[o3], wy = p3[o3 + 1], wz = p3[o3 + 2];
    const X = r00 * wx + r01 * wy + r02 * wz + tx;
    const Y = r10 * wx + r11 * wy + r12 * wz + ty;
    const Z = r20 * wx + r21 * wy + r22 * wz + tz;
    if (Z <= 1e-6) return false;
    const invZ = 1 / Z, x = X * invZ, y = Y * invZ;
    const ex = fx * x + cx - p2[o2], ey = fy * y + cy - p2[o2 + 1], rSq = ex * ex + ey * ey;
    if (mode === 0) { total += rSq; continue; }
    const r = Math.sqrt(rSq);
    total += r <= delta ? 0.5 * rSq : delta * (r - 0.5 * delta);
    if (mode === 1) continue;
    const w = r <= delta ? 1 : delta / r;
    f[O_J0] = -fx * x * y; f[O_J0 + 1] = fx * (1 + x * x); f[O_J0 + 2] = -fx * y; f[O_J0 + 3] = fx * invZ; f[O_J0 + 4] = 0; f[O_J0 + 5] = -fx * x * invZ;
    f[O_J1] = -fy * (1 + y * y); f[O_J1 + 1] = fy * x * y; f[O_J1 + 2] = fy * x; f[O_J1 + 3] = 0; f[O_J1 + 4] = fy * invZ; f[O_J1 + 5] = -fy * y * invZ;
    f[O_W] = w;
    for (let a = 0; a < 6; a++) f[O_JTE + a] -= w * (f[O_J0 + a] * ex + f[O_J1 + a] * ey);
    addGram(f, O_JTJ, O_J0, O_J1, 6);
  }
  if (mode === 2) symSq(f, O_JTJ, 6);
  f[O_CAM + 5] = mode === 0 ? Math.sqrt(total / n) : total;
  return true;
}

function addGram(f: Float64Array, g: number, rx: number, ry: number, dim: number): void {
  const w = f[O_W];
  for (let a = 0; a < dim; a++) {
    const a0 = f[rx + a] * w, a1 = f[ry + a] * w, ao = g + a * dim;
    for (let b = a; b < dim; b++) f[ao + b] += a0 * f[rx + b] + a1 * f[ry + b];
  }
}

function symSq(f: Float64Array, off: number, dim: number): void {
  for (let a = 0; a < dim; a++) for (let b = 0; b < a; b++) f[off + a * dim + b] = f[off + b * dim + a];
}

function chol6(f: Float64Array): boolean {
  for (let i = 0; i < 6; i++) {
    const io = O_A6 + i * 6;
    for (let j = 0; j <= i; j++) {
      const jo = O_A6 + j * 6;
      let s = f[io + j];
      for (let k = 0; k < j; k++) s -= f[io + k] * f[jo + k];
      if (i === j) {
        if (s <= 1e-15 || !Number.isFinite(s)) return false;
        f[io + i] = Math.sqrt(s);
      } else f[io + j] = s / f[jo + j];
    }
  }
  for (let i = 0; i < 6; i++) {
    let s = f[O_JTE + i];
    for (let k = 0; k < i; k++) s -= f[O_A6 + i * 6 + k] * f[O_D6 + k];
    f[O_D6 + i] = s / f[O_A6 + i * 7];
  }
  for (let i = 5; i >= 0; i--) {
    let s = f[O_D6 + i];
    for (let k = i + 1; k < 6; k++) s -= f[O_A6 + k * 6 + i] * f[O_D6 + k];
    f[O_D6 + i] = s / f[O_A6 + i * 7];
  }
  return true;
}
