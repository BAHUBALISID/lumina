import { Jacobi3x3, type Jacobi3x3Workspace, Mat3, Vec3 } from '../math/index.js';

export interface PlaneDetectorOptions {
  maxPoints?: number;
  distanceThreshold?: number;
  maxIterations?: number;
  confidence?: number;
  minInliers?: number;
  scoreSampleCap?: number;
  seed?: number;
}

export interface DetectedPlane {
  found: boolean;
  readonly normal: Vec3;
  readonly offset: number;
  readonly centroid: Vec3;
  readonly tangentU: Vec3;
  readonly tangentV: Vec3;
  readonly extent: Float32Array;
  inlierCount: number;
  readonly polygon2D: Float32Array;
  readonly polygon3D: Float32Array;
  hullCount: number;
  readonly inlierIndices: Uint32Array;
}

interface PlaneCtx {
  readonly cfg: Float64Array; // [maxPts, thresh, maxIter, minIn, cap, logConf, seed]
  readonly cov: Mat3;
  readonly j: Jacobi3x3Workspace;
  readonly proj: Float32Array;
  readonly sortIdx: Int32Array;
  readonly stack: Int32Array;
  readonly v: Vec3[]; // 0..5: p0,p1,p2,e1,e2,n
}

/** Fast early-exit RANSAC + Jacobi 3x3 analytical plane solver + 2D Monotone Chain convex hull. */
export class PlaneDetector {
  readonly maxPoints: number;
  readonly result: DetectedPlane;
  private readonly x: PlaneCtx;

  constructor(options: PlaneDetectorOptions = {}) {
    const maxN = options.maxPoints ?? 4096;
    this.maxPoints = maxN;
    const v: Vec3[] = [];
    for (let i = 0; i < 6; i++) v.push(Vec3.create());
    const cfg = new Float64Array([
      maxN,
      options.distanceThreshold ?? 0.02,
      options.maxIterations ?? 96,
      options.minInliers ?? 12,
      options.scoreSampleCap ?? 256,
      Math.log(Math.max(1e-6, 1 - (options.confidence ?? 0.99))),
      (options.seed ?? 0x9e3779b9) >>> 0,
      0,
    ]);
    this.x = {
      cfg,
      cov: Mat3.create(),
      j: Jacobi3x3.createWorkspace(),
      proj: new Float32Array(maxN * 2),
      sortIdx: new Int32Array(maxN),
      stack: new Int32Array(maxN * 2),
      v,
    };
    this.result = {
      found: false,
      normal: Vec3.create(0, 1, 0),
      get offset() { return cfg[7]; },
      centroid: Vec3.create(),
      tangentU: Vec3.create(1, 0, 0),
      tangentV: Vec3.create(0, 0, 1),
      extent: new Float32Array(2),
      inlierCount: 0,
      polygon2D: new Float32Array(maxN * 2),
      polygon3D: new Float32Array(maxN * 3),
      hullCount: 0,
      inlierIndices: new Uint32Array(maxN),
    };
  }

  /** Detect dominant plane from packed `[x, y, z, ...]` point cloud (`0` heap allocations). */
  detect(points: Float32Array, pointCount = Math.floor(points.length / 3), expectedNormal?: Vec3): DetectedPlane {
    return detectPlane(this.x, this.result, points, pointCount < this.maxPoints ? pointCount : this.maxPoints, expectedNormal);
  }
}

function detectPlane(x: PlaneCtx, res: DetectedPlane, pts: Float32Array, count: number, expectedNormal?: Vec3): DetectedPlane {
  res.found = false; res.inlierCount = 0; res.hullCount = 0;
  const c = x.cfg, thresh = c[1], minIn = c[3], capSample = c[4], logConf = c[5];
  if (count < 3 || count < minIn) return res;

  const stride = count > capSample ? Math.floor(count / capSample) : 1;
  const sampled = Math.ceil(count / stride);
  let bestNx = 0, bestNy = 1, bestNz = 0, bestD = 0, bestScore = 0;
  let cap = c[2], rng = (c[6] | 0) || 1;
  const p0 = x.v[0], p1 = x.v[1], p2 = x.v[2], e1 = x.v[3], e2 = x.v[4], nTmp = x.v[5];

  for (let iter = 0; iter < cap; iter++) {
    for (let k = 0; k < 3; k++) {
      rng ^= rng << 13; rng ^= rng >>> 17; rng ^= rng << 5;
      x.sortIdx[k] = (rng >>> 0) % count;
    }
    const i0 = x.sortIdx[0], i1 = x.sortIdx[1], i2 = x.sortIdx[2];
    if (i0 === i1 || i1 === i2 || i0 === i2) continue;

    Vec3.readAt(p0, pts, i0); Vec3.readAt(p1, pts, i1); Vec3.readAt(p2, pts, i2);
    Vec3.cross(nTmp, Vec3.sub(e1, p1, p0), Vec3.sub(e2, p2, p0));
    const nSq = nTmp[0] * nTmp[0] + nTmp[1] * nTmp[1] + nTmp[2] * nTmp[2];
    if (nSq <= 1e-12) continue;

    const inv = 1 / Math.sqrt(nSq);
    const nx = nTmp[0] * inv, ny = nTmp[1] * inv, nz = nTmp[2] * inv;
    const d = -(nx * p0[0] + ny * p0[1] + nz * p0[2]);

    let score = 0;
    for (let k = 0; k < count; k += stride) {
      const o = k * 3;
      const dist = nx * pts[o] + ny * pts[o + 1] + nz * pts[o + 2] + d;
      if (dist >= -thresh && dist <= thresh) score++;
    }
    if (score > bestScore) {
      bestScore = score; bestNx = nx; bestNy = ny; bestNz = nz; bestD = d;
      const w = score / sampled;
      if (w >= 0.999) break;
      if (w * w * w > 1e-6) {
        const need = Math.ceil(logConf / Math.log(1 - w * w * w));
        if (need < cap) cap = need > 8 ? need : 8;
      }
    }
  }
  if (bestScore < 3) return res;

  const inliers = res.inlierIndices;
  let nIn = 0, cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < count; i++) {
    const o = i * 3, px = pts[o], py = pts[o + 1], pz = pts[o + 2];
    const dist = bestNx * px + bestNy * py + bestNz * pz + bestD;
    if (dist >= -thresh && dist <= thresh) { inliers[nIn++] = i; cx += px; cy += py; cz += pz; }
  }
  if (nIn < minIn) return res;

  const invN = 1 / nIn;
  cx *= invN; cy *= invN; cz *= invN;
  Vec3.set(res.centroid, cx, cy, cz);

  Mat3.zero(x.cov);
  for (let i = 0; i < nIn; i++) {
    const o = inliers[i] * 3;
    p0[0] = pts[o] - cx; p0[1] = pts[o + 1] - cy; p0[2] = pts[o + 2] - cz;
    Mat3.addOuterProduct(x.cov, p0, p0);
  }
  for (let k = 0; k < 9; k++) x.cov[k] *= invN;
  Jacobi3x3.solve(x.j, x.cov);
  Jacobi3x3.extractEigenvector(res.tangentU, x.j, 0);
  Jacobi3x3.extractEigenvector(res.tangentV, x.j, 1);
  Jacobi3x3.extractEigenvector(res.normal, x.j, 2);

  if (expectedNormal && dot3(res.normal, expectedNormal) < 0) {
    Vec3.negate(res.normal, res.normal); Vec3.negate(res.tangentV, res.tangentV);
  }
  c[7] = -dot3(res.normal, res.centroid);
  res.inlierCount = nIn;

  const proj = x.proj;
  const ux = res.tangentU[0], uy = res.tangentU[1], uz = res.tangentU[2];
  const vx = res.tangentV[0], vy = res.tangentV[1], vz = res.tangentV[2];
  let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
  for (let i = 0; i < nIn; i++) {
    const o = inliers[i] * 3, dx = pts[o] - cx, dy = pts[o + 1] - cy, dz = pts[o + 2] - cz;
    const u = dx * ux + dy * uy + dz * uz, v = dx * vx + dy * vy + dz * vz;
    proj[i << 1] = u; proj[(i << 1) + 1] = v; x.sortIdx[i] = i;
    if (u < minU) minU = u; if (u > maxU) maxU = u;
    if (v < minV) minV = v; if (v > maxV) maxV = v;
  }
  res.extent[0] = maxU - minU; res.extent[1] = maxV - minV;

  shellsortUV(x.sortIdx, proj, nIn);
  const hullCount = buildMonotoneHull(x.sortIdx, proj, x.stack, nIn);
  res.hullCount = hullCount;
  for (let k = 0; k < hullCount; k++) {
    const s = x.stack[k] << 1, u = proj[s], v = proj[s + 1];
    res.polygon2D[k << 1] = u; res.polygon2D[(k << 1) + 1] = v;
    const k3 = k * 3;
    res.polygon3D[k3] = cx + ux * u + vx * v;
    res.polygon3D[k3 + 1] = cy + uy * u + vy * v;
    res.polygon3D[k3 + 2] = cz + uz * u + vz * v;
  }
  res.found = hullCount >= 3;
  return res;
}

function dot3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function shellsortUV(idx: Int32Array, proj: Float32Array, n: number): void {
  let gap = 1;
  while (gap < n / 3) gap = gap * 3 + 1;
  for (; gap > 0; gap = ((gap - 1) / 3) | 0) {
    for (let i = gap; i < n; i++) {
      const k = idx[i];
      let j = i;
      for (; j >= gap && ltUV(proj, k, idx[j - gap]); j -= gap) idx[j] = idx[j - gap];
      idx[j] = k;
    }
  }
}

function ltUV(proj: Float32Array, a: number, b: number): boolean {
  const oa = a << 1, ob = b << 1;
  return proj[oa] < proj[ob] || (proj[oa] === proj[ob] && proj[oa + 1] < proj[ob + 1]);
}

function buildMonotoneHull(idx: Int32Array, proj: Float32Array, hull: Int32Array, n: number): number {
  let k = 0;
  for (let pass = 0; pass < 2; pass++) {
    const limit = pass === 0 ? 2 : k + 1, start = pass === 0 ? 0 : n - 2, end = pass === 0 ? n : -1, step = pass === 0 ? 1 : -1;
    for (let i = start; i !== end; i += step) {
      const p = idx[i], px = proj[p << 1], py = proj[(p << 1) + 1];
      while (k >= limit) {
        const a = hull[k - 2] << 1, b = hull[k - 1] << 1;
        if ((proj[b] - proj[a]) * (py - proj[a + 1]) - (proj[b + 1] - proj[a + 1]) * (px - proj[a]) > 1e-8) break;
        k--;
      }
      hull[k++] = p;
    }
  }
  return k > 1 ? k - 1 : k;
}
