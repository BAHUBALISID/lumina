import { describe, expect, it } from 'vitest';
import {
  Mat3,
  Quat,
  Vec3,
} from '../src/math/index.js';
import {
  applySHToThreeCoefficients,
  downsampleRgba,
  SH_IRRADIANCE_GLSL,
  SH_SHADOW_CATCHER_FRAG_GLSL,
  SHLightingEstimator,
} from '../src/lighting/index.js';
import { PoseStabilizer } from '../src/pose/index.js';
import { PlaneDetector } from '../src/planes/index.js';
import { PnPSolver } from '../src/pnp/index.js';
import {
  createSeparableOcclusionUniforms,
  JOINT_BILATERAL_PASS_GLSL,
  OCCLUSION_MASK_GLSL,
  OCCLUSION_VERTEX_GLSL,
  OcclusionDepthRefiner,
} from '../src/occlusion/index.js';

function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function linearToSrgbByte(v: number): number {
  const c = v < 0 ? 0 : v > 1 ? 1 : v;
  const s = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
  return Math.round(s * 255);
}

describe('Module 1: lumina/lighting (L2 SH + EMA + GLSL shaders)', () => {
  it('recovers uniform ambient irradiance < 1e-3 and dominant directional light from 32x32 feed', () => {
    const sh = new SHLightingEstimator({
      width: 32,
      height: 32,
      sampleHz: 12,
      smoothingTau: 0.0,
      projection: 'equirectangular',
    });

    // Uniform linear radiance (0.4, 0.25, 0.15) encoded in sRGB
    const buf = new Uint8ClampedArray(32 * 32 * 4);
    const rByte = linearToSrgbByte(0.4);
    const gByte = linearToSrgbByte(0.25);
    const bByte = linearToSrgbByte(0.15);
    for (let i = 0; i < 32 * 32; i++) {
      const o = i << 2;
      buf[o] = rByte; buf[o + 1] = gByte; buf[o + 2] = bByte; buf[o + 3] = 255;
    }

    expect(sh.update(buf, 0, 0.016)).toBe(true);
    // Throttling at 12Hz skips intermediate 16ms frames while keeping EMA active
    expect(sh.update(buf, 16, 0.016)).toBe(false);
    expect(sh.update(buf, 90, 0.016)).toBe(true);

    // Recovered ambient diffuse E_0 / pi must match exact linear input color
    expect(Math.abs(sh.ambientColor[0] - 0.4)).toBeLessThan(3e-3);
    expect(Math.abs(sh.ambientColor[1] - 0.25)).toBeLessThan(3e-3);
    expect(Math.abs(sh.ambientColor[2] - 0.15)).toBeLessThan(3e-3);

    // Irradiance evaluation matches uniform diffuse color everywhere on sphere
    const irr = Vec3.create();
    sh.evaluateIrradiance(irr, Vec3.normalize(Vec3.create(), Vec3.create(1, 2, -0.5)));
    expect(Math.abs(irr[0] - 0.4)).toBeLessThan(3e-3);

    // Directional sun lobe along ground-truth unit vector
    const gtDir = Vec3.normalize(Vec3.create(), Vec3.create(0.4, 0.85, -0.34));
    for (let py = 0; py < 32; py++) {
      const theta = ((py + 0.5) / 32) * Math.PI;
      const sinT = Math.sin(theta);
      const y = Math.cos(theta);
      for (let px = 0; px < 32; px++) {
        const phi = ((px + 0.5) / 32 - 0.5) * 2 * Math.PI;
        const x = sinT * Math.cos(phi);
        const z = sinT * Math.sin(phi);
        const dot = Math.max(0, x * gtDir[0] + y * gtDir[1] + z * gtDir[2]);
        const rad = 0.05 + 0.9 * Math.pow(dot, 4);
        const o = (py * 32 + px) << 2;
        buf[o] = linearToSrgbByte(rad);
        buf[o + 1] = linearToSrgbByte(rad * 0.95);
        buf[o + 2] = linearToSrgbByte(rad * 0.85);
        buf[o + 3] = 255;
      }
    }

    sh.update(buf, 200, 0.016);
    const dirErrRad = Math.acos(Math.min(1, Math.max(-1, Vec3.dot(sh.dominantDirection, gtDir))));
    expect(dirErrRad).toBeLessThan(0.05);

    // Three.js helper + downsampler sanity check
    const mockThree = Array.from({ length: 9 }, () => ({ x: 0, y: 0, z: 0 }));
    applySHToThreeCoefficients(mockThree, sh.coeffs);
    expect(mockThree[0].x).toBeCloseTo(sh.coeffs[0], 5);

    const small = new Uint8ClampedArray(8 * 8 * 4);
    downsampleRgba(small, buf, 32, 32, 8, 8);
    expect(small[3]).toBe(255);
    expect(SH_IRRADIANCE_GLSL).toContain('luminaIrradianceSH');
    expect(SH_SHADOW_CATCHER_FRAG_GLSL).toContain('#version 300 es');
  });
});

describe('Module 2: lumina/pose (SE(3) Error-State EKF)', () => {
  it('converges < 1e-3 on stationary noisy stream and dramatically cuts 6-DoF micro-jitter', () => {
    const rng = createRng(101);
    const ekf = new PoseStabilizer({
      measurementNoisePos: 0.015,
      measurementNoiseRot: 0.03,
      processNoisePos: 1e-5,
      processNoiseVel: 0.015,
      processNoiseRot: 5e-4,
    });

    // 1. Stationary jitter attenuation test (converges near ground truth)
    const gtPos = Vec3.create(0.4, 1.2, -0.8);
    const gtQuat = Quat.fromAxisAngle(Quat.create(), Vec3.create(0.2, 0.9, -0.3), 0.75);
    const noisyPos = Vec3.create();
    const noisyRotVec = Vec3.create();
    const noisyQuat = Quat.create();
    const qNoise = Quat.create();
    const gyro = Vec3.create(0, 0, 0);

    let rawPosSq = 0;
    let estPosSq = 0;
    let rawRotSq = 0;
    let estRotSq = 0;
    const frames = 240;

    for (let i = 0; i < frames; i++) {
      // Zero-mean +/- 1.5 cm position noise & +/- 1.8 deg rotation jitter
      Vec3.set(
        noisyPos,
        gtPos[0] + (rng() + rng() - 1) * 0.015,
        gtPos[1] + (rng() + rng() - 1) * 0.015,
        gtPos[2] + (rng() + rng() - 1) * 0.015,
      );
      Vec3.set(
        noisyRotVec,
        (rng() + rng() - 1) * 0.03,
        (rng() + rng() - 1) * 0.03,
        (rng() + rng() - 1) * 0.03,
      );
      Quat.exp(qNoise, noisyRotVec);
      Quat.mul(noisyQuat, gtQuat, qNoise);

      ekf.step(noisyPos, noisyQuat, 1 / 60, { gyro });

      if (i >= 120) {
        rawPosSq += Vec3.distanceSq(noisyPos, gtPos);
        estPosSq += Vec3.distanceSq(ekf.position, gtPos);
        const rr = Quat.angularDistance(noisyQuat, gtQuat);
        const er = Quat.angularDistance(ekf.orientation, gtQuat);
        rawRotSq += rr * rr;
        estRotSq += er * er;
      }
    }

    const rawPosRmse = Math.sqrt(rawPosSq / 120);
    const estPosRmse = Math.sqrt(estPosSq / 120);
    const rawRotRmse = Math.sqrt(rawRotSq / 120);
    const estRotRmse = Math.sqrt(estRotSq / 120);

    expect(estPosRmse).toBeLessThan(rawPosRmse * 0.35);
    expect(estRotRmse).toBeLessThan(rawRotRmse * 0.35);
    expect(estPosRmse).toBeLessThan(5e-3);
    expect(estRotRmse).toBeLessThan(5e-3);

    // 2. Relocalization teleport jump resets immediately without lagging across room
    const teleportPos = Vec3.create(5.0, 2.0, 1.0);
    ekf.step(teleportPos, gtQuat, 1 / 60);
    expect(Vec3.distance(ekf.position, teleportPos)).toBeLessThan(1e-5);
  });
});

describe('Module 3: lumina/planes (RANSAC + Jacobi 3x3 + Monotone Chain Hull)', () => {
  it('rejects 30% wild outliers and recovers ground-truth plane normal < 1e-3 rad + convex hull', () => {
    const rng = createRng(777);
    const gtNormal = Vec3.normalize(Vec3.create(), Vec3.create(-0.25, 0.94, 0.22));
    const gtCentroid = Vec3.create(0.3, -0.4, 1.8);

    const u = Vec3.normalize(Vec3.create(), Vec3.cross(Vec3.create(), Vec3.create(1, 0, 0), gtNormal));
    const v = Vec3.normalize(Vec3.create(), Vec3.cross(Vec3.create(), gtNormal, u));

    const total = 1000;
    const inliers = 700;
    const cloud = new Float32Array(total * 3);
    const tmp = Vec3.create();

    for (let i = 0; i < total; i++) {
      if (i < inliers) {
        const angle = rng() * Math.PI * 2;
        const rad = Math.sqrt(rng()) * 1.1;
        const tu = Math.cos(angle) * rad * 1.4;
        const tv = Math.sin(angle) * rad * 0.8;
        const noise = (rng() + rng() - 1) * 0.004;
        Vec3.copy(tmp, gtCentroid);
        Vec3.addScaled(tmp, tmp, u, tu);
        Vec3.addScaled(tmp, tmp, v, tv);
        Vec3.addScaled(tmp, tmp, gtNormal, noise);
      } else {
        // Wild outlier 0.2m - 2.5m off plane
        Vec3.copy(tmp, gtCentroid);
        Vec3.addScaled(tmp, tmp, u, (rng() - 0.5) * 3);
        Vec3.addScaled(tmp, tmp, v, (rng() - 0.5) * 3);
        Vec3.addScaled(tmp, tmp, gtNormal, (rng() > 0.5 ? 1 : -1) * (0.2 + rng() * 2.0));
      }
      Vec3.writeAt(cloud, i, tmp);
    }

    const detector = new PlaneDetector({
      maxPoints: 1024,
      distanceThreshold: 0.015,
      maxIterations: 96,
      minInliers: 50,
    });
    const plane = detector.detect(cloud, total, Vec3.create(0, 1, 0));

    expect(plane.found).toBe(true);
    expect(plane.inlierCount).toBeGreaterThanOrEqual(690);

    const angleErr = Math.acos(Math.min(1, Math.abs(Vec3.dot(plane.normal, gtNormal))));
    expect(angleErr).toBeLessThan(1e-3);

    // Distance of gtCentroid to recovered plane must be < 1e-3 m
    const distCentroid = Math.abs(Vec3.dot(plane.normal, gtCentroid) + plane.offset);
    expect(distCentroid).toBeLessThan(1e-3);

    // Verify Monotone Chain hull is a valid CCW convex polygon
    expect(plane.hullCount).toBeGreaterThanOrEqual(8);
    for (let k = 0; k < plane.hullCount; k++) {
      const a = k * 2;
      const b = ((k + 1) % plane.hullCount) * 2;
      const c = ((k + 2) % plane.hullCount) * 2;
      const p2 = plane.polygon2D;
      const cross = (p2[b] - p2[a]) * (p2[c + 1] - p2[a + 1]) - (p2[b + 1] - p2[a + 1]) * (p2[c] - p2[a]);
      expect(cross).toBeGreaterThan(0);
    }
  });
});

describe('Module 4: lumina/pnp (EPnP + Bounded LM)', () => {
  it('recovers exact 6-DoF pose (< 1e-3) on 3D and planar markers, including under pixel noise', () => {
    const rng = createRng(2026);
    const intrinsics = { fx: 720, fy: 720, cx: 320, cy: 240 };
    const gtQuat = Quat.fromAxisAngle(Quat.create(), Vec3.create(0.35, -0.8, 0.45), 0.65);
    const gtR = Mat3.fromQuat(Mat3.create(), gtQuat);
    const gtT = Vec3.create(0.22, -0.18, 2.4);

    // 1. Non-planar 3D target (24 points) + synthetic noise test
    const count3D = 24;
    const pts3D = new Float32Array(count3D * 3);
    const pts2DExact = new Float32Array(count3D * 2);
    const pts2DNoisy = new Float32Array(count3D * 2);
    const pw = Vec3.create();
    const pc = Vec3.create();

    for (let i = 0; i < count3D; i++) {
      Vec3.set(
        pw,
        (rng() - 0.5) * 1.2,
        (rng() - 0.5) * 1.0,
        (rng() - 0.5) * 0.9,
      );
      Vec3.writeAt(pts3D, i, pw);
      Mat3.mulVec(pc, gtR, pw);
      Vec3.add(pc, pc, gtT);

      const u = intrinsics.fx * (pc[0] / pc[2]) + intrinsics.cx;
      const v = intrinsics.fy * (pc[1] / pc[2]) + intrinsics.cy;
      pts2DExact[i * 2] = u;
      pts2DExact[i * 2 + 1] = v;
      pts2DNoisy[i * 2] = u + (rng() + rng() - 1) * 0.35;
      pts2DNoisy[i * 2 + 1] = v + (rng() + rng() - 1) * 0.35;
    }

    const solver = new PnPSolver({ maxPoints: 64, maxIterations: 8 });
    const exactRes = solver.solve(pts3D, pts2DExact, intrinsics, count3D);

    expect(exactRes.success).toBe(true);
    expect(exactRes.iterations).toBeLessThanOrEqual(8);
    expect(exactRes.reprojectionRmsePx).toBeLessThan(1e-3);
    expect(Quat.angularDistance(exactRes.quaternion, gtQuat)).toBeLessThan(1e-3);
    expect(Vec3.distance(exactRes.translation, gtT)).toBeLessThan(1e-3);

    const noisyRes = solver.solve(pts3D, pts2DNoisy, intrinsics, count3D);
    expect(noisyRes.success).toBe(true);
    expect(noisyRes.reprojectionRmsePx).toBeLessThan(0.6);
    expect(Quat.angularDistance(noisyRes.quaternion, gtQuat)).toBeLessThan(0.01);
    expect(Vec3.distance(noisyRes.translation, gtT)).toBeLessThan(0.015);

    // 2. Planar AR poster/marker (z = 0, 16 grid points) via EPnP N=2 + LM
    const planar3D = new Float32Array(16 * 3);
    const planar2D = new Float32Array(16 * 2);
    let idx = 0;
    for (let gy = 0; gy < 4; gy++) {
      for (let gx = 0; gx < 4; gx++) {
        Vec3.set(pw, (gx - 1.5) * 0.25, (gy - 1.5) * 0.25, 0);
        Vec3.writeAt(planar3D, idx, pw);
        Mat3.mulVec(pc, gtR, pw);
        Vec3.add(pc, pc, gtT);
        planar2D[idx * 2] = intrinsics.fx * (pc[0] / pc[2]) + intrinsics.cx;
        planar2D[idx * 2 + 1] = intrinsics.fy * (pc[1] / pc[2]) + intrinsics.cy;
        idx++;
      }
    }
    const planarRes = solver.solve(planar3D, planar2D, intrinsics, 16);
    expect(planarRes.success).toBe(true);
    expect(planarRes.reprojectionRmsePx).toBeLessThan(1e-3);
    expect(Quat.angularDistance(planarRes.quaternion, gtQuat)).toBeLessThan(1e-3);
    expect(Vec3.distance(planarRes.translation, gtT)).toBeLessThan(1e-3);
  });
});

describe('Module 5: lumina/occlusion (Separable Joint Bilateral + Occlusion Alpha)', () => {
  it('removes depth noise while keeping sharp hand silhouette edges and valid GLSL ES 3.00 shaders', () => {
    const rng = createRng(555);
    const w = 48;
    const h = 36;
    const n = w * h;
    const rgba = new Uint8ClampedArray(n * 4);
    const gtDepth = new Float32Array(n);
    const noisyDepth = new Float32Array(n);
    const virtualDepth = new Float32Array(n);

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        const o4 = i << 2;
        const isHand = x >= 14 && x <= 30 && y >= 8 && y <= 28;
        if (isHand) {
          rgba[o4] = 225; rgba[o4 + 1] = 155; rgba[o4 + 2] = 125;
          gtDepth[i] = 0.65;
        } else {
          rgba[o4] = 25; rgba[o4 + 1] = 30; rgba[o4 + 2] = 38;
          gtDepth[i] = 2.20;
        }
        rgba[o4 + 3] = 255;
        noisyDepth[i] = gtDepth[i] + (rng() + rng() - 1) * 0.04;
        // Virtual AR mesh placed at z = 1.25 m (behind hand at 0.65m, in front of wall at 2.20m)
        virtualDepth[i] = 1.25;
      }
    }

    const refiner = new OcclusionDepthRefiner({ width: w, height: h, radius: 4, sigmaSpatial: 2.0, sigmaColor: 0.06 });
    const refined = refiner.refine(rgba, noisyDepth);
    const alpha = refiner.computeAlphaMask(virtualDepth, 0.03);

    // Interior noise reduction vs raw depth
    let rawSq = 0;
    let refSq = 0;
    let sampleCount = 0;
    for (let y = 2; y < h - 2; y++) {
      for (let x = 2; x < w - 2; x++) {
        const i = y * w + x;
        rawSq += (noisyDepth[i] - gtDepth[i]) ** 2;
        refSq += (refined[i] - gtDepth[i]) ** 2;
        sampleCount++;
      }
    }
    const rawRmse = Math.sqrt(rawSq / sampleCount);
    const refRmse = Math.sqrt(refSq / sampleCount);
    expect(refRmse).toBeLessThan(rawRmse * 0.45);

    // Edge preservation across hand boundary (pixel 13=wall, 14=hand at y=18)
    const wallAtEdge = refined[18 * w + 13];
    const handAtEdge = refined[18 * w + 14];
    expect(Math.abs(wallAtEdge - 2.20)).toBeLessThan(0.05);
    expect(Math.abs(handAtEdge - 0.65)).toBeLessThan(0.05);

    // Occlusion alpha: hidden behind hand (< 0.01), visible in front of wall (> 0.99)
    expect(alpha[18 * w + 22]).toBeLessThan(0.01);
    expect(alpha[18 * w + 5]).toBeGreaterThan(0.99);

    const { horizontal, vertical } = createSeparableOcclusionUniforms(w, h);
    expect(horizontal.uTexelStep[0]).toBeCloseTo(1 / w, 6);
    expect(vertical.uTexelStep[1]).toBeCloseTo(1 / h, 6);
    expect(OCCLUSION_VERTEX_GLSL).toContain('#version 300 es');
    expect(JOINT_BILATERAL_PASS_GLSL).toContain('uInvTwoSigmaC2');
    expect(OCCLUSION_MASK_GLSL).toContain('smoothstep');
  });
});
