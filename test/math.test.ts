import { describe, expect, it } from 'vitest';
import {
  DEG2RAD,
  Jacobi3x3,
  Mat3,
  Mat4,
  PI,
  Quat,
  Vec3,
} from '../src/index.js';

function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function expectCloseArray(actual: Float32Array, expected: readonly number[], tol = 1e-5): void {
  expect(actual.length).toBe(expected.length);
  for (let i = 0; i < expected.length; i++) {
    expect(Math.abs(actual[i] - expected[i])).toBeLessThanOrEqual(tol);
  }
}

describe('Vec3 zero-allocation operations', () => {
  it('performs basic arithmetic, cross products, and safe normalization', () => {
    const a = Vec3.create(1, 2, 3);
    const b = Vec3.create(4, -5, 6);
    const out = Vec3.create();

    Vec3.add(out, a, b);
    expectCloseArray(out, [5, -3, 9]);

    Vec3.sub(out, a, b);
    expectCloseArray(out, [-3, 7, -3]);

    Vec3.addScaled(out, a, b, 0.5);
    expectCloseArray(out, [3, -0.5, 6]);

    Vec3.cross(out, a, b);
    expectCloseArray(out, [27, 6, -13]);

    expect(Vec3.dot(a, b)).toBe(12);
    expect(Vec3.distance(a, b)).toBeCloseTo(Math.sqrt(9 + 49 + 9), 5);

    const zero = Vec3.create(0, 0, 0);
    Vec3.normalize(out, zero);
    expectCloseArray(out, [0, 0, 0]);
  });

  it('is alias-safe when out aliases inputs and reads packed point clouds without subarrays', () => {
    const v = Vec3.create(1, 0, 0);
    const y = Vec3.create(0, 1, 0);
    Vec3.cross(v, v, y);
    expectCloseArray(v, [0, 0, 1]);

    const packed = new Float32Array([1, 2, 3, -4, 5, 6]);
    const p = Vec3.create();
    Vec3.readAt(p, packed, 1);
    expectCloseArray(p, [-4, 5, 6]);
    Vec3.set(p, 7, 8, 9);
    Vec3.writeAt(packed, 0, p);
    expect(packed[0]).toBe(7);
    expect(packed[1]).toBe(8);
    expect(packed[2]).toBe(9);
  });
});

describe('Mat3 column-major & SO(3) Lie operations', () => {
  it('multiplies, inverts, handles singularities, and stays alias-safe', () => {
    const a = Mat3.create();
    const b = Mat3.create();
    Mat3.setRowMajor(a, 1, 2, 0, 0, 1, 3, 2, -1, 1);
    Mat3.setRowMajor(b, 2, 0, 1, 1, 1, 0, 0, 3, 2);

    const ab = Mat3.create();
    Mat3.mul(ab, a, b);
    // Row 0: [1*2+2*1+0, 0+2+0, 1+0+0] = [4, 2, 1]
    // Row 1: [1, 1+9=10, 6]
    // Row 2: [3, -1+3=2, 4]
    expectCloseArray(ab, [4, 1, 3, 2, 10, 2, 1, 6, 4]);

    const aAlias = Mat3.copy(Mat3.create(), a);
    Mat3.mul(aAlias, aAlias, b);
    expectCloseArray(aAlias, Array.from(ab));

    const bAlias = Mat3.copy(Mat3.create(), b);
    Mat3.mul(bAlias, a, bAlias);
    expectCloseArray(bAlias, Array.from(ab));

    const inv = Mat3.create();
    expect(Mat3.invert(inv, ab)).toBe(true);
    const eye = Mat3.mul(Mat3.create(), ab, inv);
    expectCloseArray(eye, [1, 0, 0, 0, 1, 0, 0, 0, 1], 1e-4);

    // Alias-safe invert
    expect(Mat3.invert(inv, ab)).toBe(true);
    expect(Mat3.invert(inv, inv)).toBe(true);
    expectCloseArray(inv, Array.from(ab), 1e-4);

    // Singular matrix leaves `out` unchanged
    const singular = Mat3.setRowMajor(Mat3.create(), 1, 2, 3, 2, 4, 6, 3, 6, 9);
    const sentinel = Mat3.setRowMajor(Mat3.create(), 9, 0, 0, 0, 9, 0, 0, 0, 9);
    expect(Mat3.invert(sentinel, singular)).toBe(false);
    expectCloseArray(sentinel, [9, 0, 0, 0, 9, 0, 0, 0, 9]);
  });

  it('round-trips expSO3 / logSO3 accurately across small, moderate, and pi rotations', () => {
    const r = Mat3.create();
    const outOmega = Vec3.create();
    const v = Vec3.create(1.5, -2.0, 0.75);
    const vSkew = Vec3.create();
    const vMat = Vec3.create();
    const S = Mat3.create();

    const testVectors: [number, number, number][] = [
      [0, 0, 0],
      [1e-6, -2e-6, 1.5e-6],
      [0.35, -0.7, 0.9],
      [PI - 1e-4, 0, 0],
      [0, PI, 0],
      [PI / Math.sqrt(3), -PI / Math.sqrt(3), PI / Math.sqrt(3)],
    ];

    for (const [wx, wy, wz] of testVectors) {
      const omega = Vec3.create(wx, wy, wz);
      Mat3.expSO3(r, omega);
      expect(Mat3.determinant(r)).toBeCloseTo(1, 5);

      // Verify skew matrix equivalence: [v]_x * omega == v x omega
      Mat3.skew(S, v);
      Mat3.mulVec(vMat, S, omega);
      Vec3.cross(vSkew, v, omega);
      expectCloseArray(vMat, Array.from(vSkew), 1e-5);

      Mat3.logSO3(outOmega, r);
      const r2 = Mat3.expSO3(Mat3.create(), outOmega);
      expectCloseArray(r2, Array.from(r), 1e-4);
    }
  });
});

describe('Quat unit quaternion & SO(3) manifold operations', () => {
  it('matches Mat3 rotation, handles Shepperd branches, exp/log, and shortest-arc slerp', () => {
    const axes: [number, number, number, number][] = [
      [1, 0, 0, 0.00001],
      [1, 0, 0, PI],
      [0, 1, 0, PI],
      [0, 0, 1, PI],
      [1, -2, 3, 72 * DEG2RAD],
      [-2, 1, -0.5, 135 * DEG2RAD],
    ];

    const q = Quat.create();
    const qFromMat = Quat.create();
    const r = Mat3.create();
    const p = Vec3.create(2.1, -1.3, 0.8);
    const rpQuat = Vec3.create();
    const rpMat = Vec3.create();

    for (const [ax, ay, az, angle] of axes) {
      const axis = Vec3.create(ax, ay, az);
      Quat.fromAxisAngle(q, axis, angle);
      Mat3.fromQuat(r, q);

      Quat.rotateVec3(rpQuat, q, p);
      Mat3.mulVec(rpMat, r, p);
      expectCloseArray(rpQuat, Array.from(rpMat), 1e-5);

      // Shepperd recovery from Mat3 must represent the exact same rotation (zero angular error)
      Quat.fromMat3(qFromMat, r);
      expect(Quat.angularDistance(q, qFromMat)).toBeLessThan(1e-5);
    }

    // exp/log round-trip including antipodal quaternion -q
    const omega = Vec3.create(0.4, -0.8, 0.25);
    Quat.exp(q, omega);
    const qNeg = Quat.set(Quat.create(), -q[0], -q[1], -q[2], -q[3]);
    const recovered = Vec3.create();
    Quat.log(recovered, qNeg);
    expectCloseArray(recovered, Array.from(omega), 1e-5);

    // Shortest-arc slerp across opposite hemispheres
    const mid = Quat.slerp(Quat.create(), q, qNeg, 0.5);
    expect(Quat.angularDistance(q, mid)).toBeLessThan(1e-5);
  });
});

describe('Mat4 rigid SE(3) & camera transforms', () => {
  it('composes, decomposes, inverts rigid transforms cleanly, and builds valid view/projection', () => {
    const q = Quat.fromAxisAngle(Quat.create(), Vec3.create(0.3, -0.8, 0.5), 1.1);
    const t = Vec3.create(1.25, -0.5, 3.75);
    const pose = Mat4.fromRotationTranslation(Mat4.create(), q, t);

    const qOut = Quat.create();
    const tOut = Vec3.create();
    Mat4.toQuatTranslation(qOut, tOut, pose);
    expect(Quat.angularDistance(q, qOut)).toBeLessThan(1e-5);
    expectCloseArray(tOut, Array.from(t), 1e-5);

    const invRigid = Mat4.invertRigid(Mat4.create(), pose);
    const invGeneral = Mat4.create();
    expect(Mat4.invert(invGeneral, pose)).toBe(true);
    expectCloseArray(invRigid, Array.from(invGeneral), 1e-5);

    const eye = Mat4.mul(Mat4.create(), pose, invRigid);
    expectCloseArray(
      eye,
      [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      1e-5,
    );

    const view = Mat4.lookAt(
      Mat4.create(),
      Vec3.create(0, 1.6, 2),
      Vec3.create(0, 0, 0),
      Vec3.create(0, 1, 0),
    );
    const proj = Mat4.perspective(Mat4.create(), 60 * DEG2RAD, 16 / 9, 0.05, 50);
    const originClip = Vec3.transformMat4(Vec3.create(), Vec3.create(0, 0, 0), Mat4.mul(Mat4.create(), proj, view));
    expect(originClip[0]).toBeCloseTo(0, 5);
    expect(originClip[1]).toBeCloseTo(0, 5);
    expect(Math.abs(originClip[2])).toBeLessThan(1);
  });
});

describe('Jacobi3x3 symmetric eigensolver', () => {
  it('recovers ground-truth plane normal from a synthetic noisy point cloud (< 1e-3 error)', () => {
    const rng = createRng(42);
    // Ground-truth unit normal n = normalize([0.3, 0.9, -0.31])
    const gtNormal = Vec3.normalize(Vec3.create(), Vec3.create(0.3, 0.9, -0.31));

    // Build orthonormal tangent basis (u, v) orthogonal to gtNormal
    const ref = Vec3.create(1, 0, 0);
    const u = Vec3.normalize(Vec3.create(), Vec3.cross(Vec3.create(), ref, gtNormal));
    const v = Vec3.normalize(Vec3.create(), Vec3.cross(Vec3.create(), gtNormal, u));

    // Synthesize 400 planar samples spanning +/- 2m with symmetric zero-mean Gaussian-like jitter +/- 2mm
    const count = 400;
    const points = new Float32Array(count * 3);
    const tmp = Vec3.create();
    const mean = Vec3.create();

    for (let i = 0; i < count; i++) {
      const tu = (rng() - 0.5) * 4.0;
      const tv = (rng() - 0.5) * 4.0;
      // Triangular noise ~ [-2mm, +2mm]
      const noise = ((rng() + rng()) - 1) * 0.002;
      Vec3.zero(tmp);
      Vec3.addScaled(tmp, tmp, u, tu);
      Vec3.addScaled(tmp, tmp, v, tv);
      Vec3.addScaled(tmp, tmp, gtNormal, noise);
      Vec3.writeAt(points, i, tmp);
      Vec3.add(mean, mean, tmp);
    }
    Vec3.scale(mean, mean, 1 / count);

    const cov = Mat3.zero(Mat3.create());
    for (let i = 0; i < count; i++) {
      Vec3.readAt(tmp, points, i);
      Vec3.sub(tmp, tmp, mean);
      Mat3.addOuterProduct(cov, tmp, tmp, 1 / count);
    }

    const ws = Jacobi3x3.createWorkspace();
    Jacobi3x3.solve(ws, cov);

    // Eigenvalues must be sorted descending and eigenvectors right-handed orthonormal
    expect(ws.eigenvalues[0]).toBeGreaterThanOrEqual(ws.eigenvalues[1]);
    expect(ws.eigenvalues[1]).toBeGreaterThanOrEqual(ws.eigenvalues[2]);
    expect(Mat3.determinant(ws.eigenvectors)).toBeCloseTo(1, 5);

    const vt = Mat3.transpose(Mat3.create(), ws.eigenvectors);
    const ortho = Mat3.mul(Mat3.create(), vt, ws.eigenvectors);
    expectCloseArray(ortho, [1, 0, 0, 0, 1, 0, 0, 0, 1], 1e-5);

    // Check residual ||C * V - V * diag(lambda)||_max < 1e-5
    const cv = Mat3.mul(Mat3.create(), cov, ws.eigenvectors);
    const colVec = Vec3.create();
    for (let c = 0; c < 3; c++) {
      Jacobi3x3.extractEigenvector(colVec, ws, c as 0 | 1 | 2);
      const lambda = ws.eigenvalues[c];
      for (let r = 0; r < 3; r++) {
        expect(Math.abs(cv[c * 3 + r] - lambda * colVec[r])).toBeLessThan(1e-5);
      }
    }

    const estNormal = Jacobi3x3.extractEigenvector(Vec3.create(), ws, 2);
    // Align orientation sign for angular error check
    const alignment = Math.abs(Vec3.dot(estNormal, gtNormal));
    const angularError = Math.acos(Math.min(1, alignment));
    expect(angularError).toBeLessThan(1e-3);
  });

  it('handles repeated eigenvalues and micro-scale covariance matrices cleanly', () => {
    const ws = Jacobi3x3.createWorkspace();

    // Scale = 1e-6 symmetric matrix
    const micro = Mat3.setRowMajor(
      Mat3.create(),
      4e-6, 1e-6, -0.5e-6,
      1e-6, 3e-6, 0.8e-6,
      -0.5e-6, 0.8e-6, 1.5e-6,
    );
    Jacobi3x3.solve(ws, micro);
    const vtV = Mat3.mul(Mat3.create(), Mat3.transpose(Mat3.create(), ws.eigenvectors), ws.eigenvectors);
    expectCloseArray(vtV, [1, 0, 0, 0, 1, 0, 0, 0, 1], 1e-5);
    expect(Mat3.determinant(ws.eigenvectors)).toBeCloseTo(1, 5);

    // Isotropic identity covariance (repeated eigenvalues)
    const iso = Mat3.scale(Mat3.create(), Mat3.create(), 2.5);
    Jacobi3x3.solve(ws, iso);
    expectCloseArray(ws.eigenvalues, [2.5, 2.5, 2.5], 1e-6);
    expect(Mat3.determinant(ws.eigenvectors)).toBeCloseTo(1, 5);
  });
});

describe('Hot-path latency budget (< 0.1ms per composite frame kernel)', () => {
  it('completes a realistic per-frame WebXR/AR math workload well below 0.1ms', () => {
    const qPose = Quat.create();
    const qDelta = Quat.create();
    const omega = Vec3.create(0.004, -0.007, 0.002);
    const pos = Vec3.create(0.1, 1.5, -0.4);
    const vel = Vec3.create(0.01, -0.005, 0.02);
    const mPose = Mat4.create();
    const mView = Mat4.create();
    const rMat = Mat3.create();
    const pWorld = Vec3.create(1.2, 0.8, -2.5);
    const pCam = Vec3.create();
    const cov = Mat3.setRowMajor(Mat3.create(), 2.1, 0.4, -0.2, 0.4, 1.7, 0.3, -0.2, 0.3, 0.012);
    const ws = Jacobi3x3.createWorkspace();
    const normal = Vec3.create();

    const step = (): void => {
      Quat.exp(qDelta, omega);
      Quat.mul(qPose, qPose, qDelta);
      Quat.normalize(qPose, qPose);
      Vec3.addScaled(pos, pos, vel, 0.016);
      Mat4.fromRotationTranslation(mPose, qPose, pos);
      Mat4.invertRigid(mView, mPose);
      Mat4.toMat3(rMat, mView);
      Vec3.transformMat4(pCam, pWorld, mView);
      Jacobi3x3.solve(ws, cov);
      Jacobi3x3.extractEigenvector(normal, ws, 2);
    };

    // Warm JIT
    for (let i = 0; i < 5_000; i++) step();

    const iterations = 50_000;
    const t0 = performance.now();
    for (let i = 0; i < iterations; i++) step();
    const elapsedMs = performance.now() - t0;
    const avgMs = elapsedMs / iterations;

    expect(Number.isFinite(normal[2])).toBe(true);
    expect(avgMs).toBeLessThan(0.1);
  });
});
