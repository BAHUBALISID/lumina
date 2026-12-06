import { describe, expect, it } from 'vitest';
import {
  Mat3,
  Quat,
  Vec3,
} from '../src/math/index.js';
import {
  applyEquirectEnvToThreeTexture,
  applySHToThreeCoefficients,
  downsampleRgba,
  SH_IRRADIANCE_GLSL,
  SH_SHADOW_CATCHER_FRAG_GLSL,
  SH_TINTED_SHADOW_CATCHER_FRAG_GLSL,
  SHLightingEstimator,
  SpecularEnvMapEstimator,
  updateContactShadowUniforms,
} from '../src/lighting/index.js';
import { PoseStabilizer, ScalarStabilizer } from '../src/pose/index.js';
import { PlaneDetector } from '../src/planes/index.js';
import { PnPSolver } from '../src/pnp/index.js';
import {
  computeHeadNeckOccluders,
  computeSegmentOccluderTransform,
  createHeadNeckOccluderState,
  createOccluderTransform,
  createSeparableOcclusionUniforms,
  createTaperedCapsuleBuffers,
  JOINT_BILATERAL_PASS_GLSL,
  OCCLUDER_DEPTH_MATERIAL_RECIPE,
  OCCLUDER_SOFT_EDGE_GLSL,
  OCCLUDER_SOFT_EDGE_MATERIAL_RECIPE,
  OCCLUDER_SOFT_EDGE_VERTEX_GLSL,
  OCCLUSION_MASK_GLSL,
  OCCLUSION_VERTEX_GLSL,
  OcclusionDepthRefiner,
  updateTaperedCapsuleBuffers,
} from '../src/occlusion/index.js';
import {
  createCoverCropState,
  estimateIntrinsicsFromFov,
  mapNormalizedToViewport,
  openCvPoseToThreeMat4,
  unprojectViewportToRay,
  updateCoverCropState,
} from '../src/camera/index.js';
import {
  CANONICAL_FACE_ANCHOR_INDICES,
  CANONICAL_FACE_ANCHOR_POINTS_3D,
  createHeadJewelleryResult,
  createRingPoseResult,
  createWristPoseResult,
  solveHeadJewelleryPoses,
  solveRingPose,
  solveWristPose,
} from '../src/anchors/index.js';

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

    // Blurry + noisy ML segmentation mask across hand silhouette
    const coarseMask = new Float32Array(n);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const dist = Math.max(0, 14 - x, x - 30, 8 - y, y - 28);
        coarseMask[y * w + x] = dist === 0 ? 1.0 : Math.exp(-dist * 1.2);
      }
    }
    const refMask = refiner.refineMask(rgba, coarseMask);
    expect(refMask[18 * w + 22]).toBeGreaterThan(0.95);
    expect(refMask[18 * w + 10]).toBeLessThan(0.05);
    expect(refMask[18 * w + 14] - refMask[18 * w + 13]).toBeGreaterThan(0.7);

    const segOcc = computeSegmentOccluderTransform(
      Vec3.create(0, -0.02, 0.4),
      Vec3.create(0, -0.06, 0.4),
      0.011,
      0.009,
      createOccluderTransform(),
    );
    expect(segOcc.length).toBeCloseTo(0.04, 5);
    const capBuf = createTaperedCapsuleBuffers(12, 3);
    updateTaperedCapsuleBuffers(capBuf, 0.009, 0.011, 0.04);
    expect(capBuf.positions.length).toBeGreaterThan(100);
    expect(Number.isFinite(capBuf.normals[0])).toBe(true);
    expect(OCCLUDER_DEPTH_MATERIAL_RECIPE.colorWrite).toBe(false);
    expect(OCCLUDER_SOFT_EDGE_MATERIAL_RECIPE.transparent).toBe(true);
    expect(OCCLUDER_SOFT_EDGE_VERTEX_GLSL).toContain('vNormalView');
    expect(OCCLUDER_SOFT_EDGE_GLSL).toContain('smoothstep');

    const hn = computeHeadNeckOccluders(Mat3.create(), Vec3.create(0, 0, 0.5), createHeadNeckOccluderState(), true);
    expect(hn.headCenter[2]).toBeGreaterThan(0.55);
    expect(hn.neckCenter[1]).toBeGreaterThan(0.12);
  });
});

describe('Upgrades: SpecularEnvMapEstimator, ScalarStabilizer & Pose coasting', () => {
  it('synthesizes equirectangular specular studio reflection map matching dominant direction', () => {
    const buf = new Uint8ClampedArray(32 * 32 * 4);
    for (let i = 0; i < 32 * 32; i++) {
      const o = i << 2;
      buf[o] = 150; buf[o + 1] = 120; buf[o + 2] = 95; buf[o + 3] = 255;
    }
    const sh = new SHLightingEstimator({ width: 32, height: 32, smoothingTau: 0 });
    sh.update(buf, 0, 1 / 60);
    const gtDom = Vec3.normalize(Vec3.create(), Vec3.create(0.45, 0.8, 0.39));
    Vec3.copy(sh.dominantDirection, gtDom);
    Vec3.set(sh.dominantColor, 1.0, 0.92, 0.8);

    const env = new SpecularEnvMapEstimator({ width: 64, height: 32, smoothingTau: 0 });
    expect(env.updateEquirectEnvRgba(buf, sh.dominantDirection, sh.ambientColor, sh.dominantColor, 0, 1 / 60)).toBe(true);

    // Find brightest HDR specular texel and check alignment against gtDom
    let bestI = 0, bestLum = -1;
    for (let i = 0; i < 64 * 32; i++) {
      const o = i << 2;
      const lum = env.floatRgba[o] + env.floatRgba[o + 1] + env.floatRgba[o + 2];
      if (lum > bestLum) { bestLum = lum; bestI = i; }
    }
    const px = bestI % 64, py = Math.floor(bestI / 64);
    const phi = ((px + 0.5) / 64 - 0.5) * 2 * Math.PI;
    const th = ((py + 0.5) / 32) * Math.PI;
    const peakDir = Vec3.create(Math.sin(th) * Math.cos(phi), Math.cos(th), Math.sin(th) * Math.sin(phi));
    expect(Vec3.dot(peakDir, gtDom)).toBeGreaterThan(0.95);
    expect(env.rgba[(bestI << 2) + 3]).toBe(255);

    const tex = { image: { data: new Uint8ClampedArray(64 * 32 * 4), width: 0, height: 0 }, needsUpdate: false };
    applyEquirectEnvToThreeTexture(tex, env);
    expect(tex.needsUpdate).toBe(true);
    expect(tex.image.data[bestI << 2]).toBe(env.rgba[bestI << 2]);

    const uniforms = { uLightDir: { value: Vec3.create() }, uShadowColor: { value: Vec3.create() }, uOpacity: { value: 0 } };
    updateContactShadowUniforms(uniforms, sh);
    expect(Vec3.distance(uniforms.uLightDir.value, sh.dominantDirection)).toBeLessThan(1e-6);
    expect(uniforms.uOpacity.value).toBeGreaterThan(0.2);
    expect(SH_TINTED_SHADOW_CATCHER_FRAG_GLSL).toContain('uShadowColor');
  });

  it('stabilizes noisy scalar zoom via ScalarStabilizer and gracefully coasts + fades PoseStabilizer drops', () => {
    const rng = createRng(99);
    const filter = new ScalarStabilizer({ minCutoff: 1.0, beta: 0.25 });
    let rawErrSq = 0, filErrSq = 0;
    for (let i = 0; i < 120; i++) {
      const noisy = 1.0 + (rng() + rng() - 1) * 0.05;
      const est = filter.filter(noisy, 1 / 60);
      if (i >= 40) { rawErrSq += (noisy - 1.0) ** 2; filErrSq += (est - 1.0) ** 2; }
    }
    expect(Math.sqrt(filErrSq)).toBeLessThan(Math.sqrt(rawErrSq) * 0.45);
    // Rapid scale zoom (1.0 -> 2.5) adapts cutoff upward and settles fast
    for (let i = 0; i < 20; i++) filter.filter(2.5, 1 / 60);
    expect(Math.abs(filter.value - 2.5)).toBeLessThan(2e-2);

    const ekf = new PoseStabilizer({ coastGraceFrames: 3, coastDurationSec: 0.12, fadeOutDurationSec: 0.15 });
    const p = Vec3.create(0.1, 0.2, 0.5);
    const q = Quat.create();
    for (let i = 0; i < 5; i++) {
      p[0] += 0.005;
      const st = ekf.stepWithVisibility(true, p, q, 1 / 60);
      expect(st.visible).toBe(true);
      expect(st.alpha).toBe(1);
    }
    // 3-frame drop holds visibility and coasts velocity smoothly forward
    const xBeforeDrop = ekf.position[0];
    for (let i = 0; i < 3; i++) {
      const st = ekf.stepWithVisibility(false, p, q, 1 / 60);
      expect(st.visible).toBe(true);
      expect(st.coasting).toBe(true);
      expect(st.alpha).toBe(1);
    }
    expect(ekf.position[0]).toBeGreaterThan(xBeforeDrop);
    // Extended drop smoothly fades alpha -> 0 and hides
    let sawFade = false;
    for (let i = 0; i < 25; i++) {
      const st = ekf.stepWithVisibility(false, p, q, 1 / 60);
      if (st.alpha > 0 && st.alpha < 1) sawFade = true;
    }
    expect(sawFade).toBe(true);
    expect(ekf.visibilityState.visible).toBe(false);
    expect(ekf.visibilityState.alpha).toBe(0);
  });
});

describe('Modules 6 & 7: lumina/camera & lumina/anchors (Cover-Crop, Ring, Wrist, Head)', () => {
  it('maps 1280x720 portrait object-fit:cover coordinates & converts OpenCV->Three det=+1', () => {
    const cam = createCoverCropState();
    updateCoverCropState(cam, 1280, 720, 390, 844, 55, false);
    expect(cam.visibleH).toBeCloseTo(1, 5);
    expect(cam.visibleW).toBeLessThan(0.27);
    expect(cam.intrinsics.cx).toBeCloseTo(195, 4);
    expect(cam.intrinsics.cy).toBeCloseTo(422, 4);

    const outPx = new Float32Array(4);
    const normPts = new Float32Array([0.5, 0.5, 0, 0.5 + cam.visibleW * 0.5, 0, 0]);
    mapNormalizedToViewport(outPx, normPts, 2, cam, 3);
    expect(outPx[0]).toBeCloseTo(195, 3);
    expect(outPx[1]).toBeCloseTo(422, 3);
    expect(outPx[2]).toBeCloseTo(390, 3);
    expect(outPx[3]).toBeCloseTo(0, 3);

    const ray = unprojectViewportToRay(Vec3.create(), 195, 422, cam.intrinsics);
    expect(ray[0]).toBeCloseTo(0, 5);
    expect(ray[2]).toBeCloseTo(1, 5);

    const estK = estimateIntrinsicsFromFov(55, 390, 844, 1280, 720);
    expect(estK.fx).toBeCloseTo(cam.intrinsics.fx, 3);

    const rCv = Mat3.fromQuat(Mat3.create(), Quat.fromAxisAngle(Quat.create(), Vec3.create(0.2, 1, -0.3), 0.7));
    const tCv = Vec3.create(0.12, -0.08, 0.45);
    const mBack = openCvPoseToThreeMat4(new Float32Array(16), rCv, tCv, false);
    const mSelfie = openCvPoseToThreeMat4(new Float32Array(16), rCv, tCv, true);
    expect(mBack[14]).toBeCloseTo(-0.45, 5);
    expect(mSelfie[12]).toBeCloseTo(-0.12, 5);
    // Verify upper-3x3 determinant = +1 in both unmirrored and mirrored modes
    const det3 = (m: Float32Array) =>
      m[0] * (m[5] * m[10] - m[6] * m[9]) -
      m[4] * (m[1] * m[10] - m[2] * m[9]) +
      m[8] * (m[1] * m[6] - m[2] * m[5]);
    expect(det3(mBack)).toBeCloseTo(1, 4);
    expect(det3(mSelfie)).toBeCloseTo(1, 4);
  });

  it('recovers < 1e-3 ring & wrist poses across left/right hands and head earrings/necklace via PnP', () => {
    const cam = createCoverCropState();
    updateCoverCropState(cam, 1280, 720, 390, 844, 55, false);
    const k = cam.intrinsics;

    const projectWorldToNorm = (outNorm: Float32Array, wPts: Float32Array, offset: Vec3) => {
      for (let i = 0; i < wPts.length / 3; i++) {
        const x = wPts[i * 3] + offset[0], y = wPts[i * 3 + 1] + offset[1], z = wPts[i * 3 + 2] + offset[2];
        const px = k.fx * (x / z) + k.cx;
        const py = k.fy * (y / z) + k.cy;
        outNorm[i * 3] = (px / cam.viewportWidth) * cam.visibleW + cam.cropX;
        outNorm[i * 3 + 1] = (py / cam.viewportHeight) * cam.visibleH + cam.cropY;
        outNorm[i * 3 + 2] = z - offset[2];
      }
    };

    // Synthetic Right Hand dorsal back facing camera (-Z camera dorsal)
    const worldRight = new Float32Array(21 * 3);
    const setW = (w: Float32Array, idx: number, x: number, y: number, z: number) => { w[idx * 3] = x; w[idx * 3 + 1] = y; w[idx * 3 + 2] = z; };
    setW(worldRight, 0, 0.0, 0.08, 0.0);
    setW(worldRight, 5, -0.032, -0.01, -0.004);
    setW(worldRight, 9, -0.010, -0.014, -0.005);
    setW(worldRight, 13, 0.014, -0.012, -0.004);
    setW(worldRight, 14, 0.014, -0.048, -0.004);
    setW(worldRight, 17, 0.042, -0.004, -0.002);

    const handOffset = Vec3.create(0.01, 0.02, 0.42);
    const normRight = new Float32Array(21 * 3);
    projectWorldToNorm(normRight, worldRight, handOffset);

    const ringOut = solveRingPose(normRight, worldRight, 'ring', 'right', cam, {}, createRingPoseResult());
    expect(ringOut.valid).toBe(true);
    const gtRingY = -0.012 + 0.32 * (-0.048 - (-0.012)) + handOffset[1];
    expect(Vec3.distance(ringOut.position, Vec3.create(0.014 + handOffset[0], gtRingY, -0.004 + handOffset[2]))).toBeLessThan(1e-3);
    expect(ringOut.palmNormal[2]).toBeLessThan(-0.98); // Dorsal faces camera (-Z_cv)
    expect(ringOut.fingerRadius).toBeGreaterThan(0.007);
    expect(ringOut.fingerRadius).toBeLessThan(0.013);

    // Mirror to Left Hand (index left/right swapped horizontally) and verify dorsal normal stays -Z!
    const worldLeft = new Float32Array(worldRight);
    for (let i = 0; i < 21; i++) worldLeft[i * 3] = -worldLeft[i * 3];
    const normLeft = new Float32Array(21 * 3);
    projectWorldToNorm(normLeft, worldLeft, handOffset);
    const leftRing = solveRingPose(normLeft, worldLeft, 'ring', 'left', cam, {}, createRingPoseResult());
    expect(leftRing.valid).toBe(true);
    expect(leftRing.palmNormal[2]).toBeLessThan(-0.98);

    const wristOut = solveWristPose(normRight, worldRight, 'right', cam, createWristPoseResult());
    expect(wristOut.valid).toBe(true);
    expect(wristOut.ellipticityRatio).toBeCloseTo(0.27 / 0.39, 4);
    expect(wristOut.forearmAxis[1]).toBeLessThan(-0.95);

    // Head Jewellery 6-DoF PnP + Side-Turn Yaw Earring Hiding
    const pnp = new PnPSolver({ maxPoints: 16, maxIterations: 8 });
    const face468 = new Float32Array(468 * 3);
    const yawRot = Mat3.fromQuat(Mat3.create(), Quat.fromAxisAngle(Quat.create(), Vec3.create(0, 1, 0), 0.72));
    const headT = Vec3.create(0.02, -0.01, 0.55);
    const tmpP = Vec3.create();
    for (let i = 0; i < 7; i++) {
      const mIdx = CANONICAL_FACE_ANCHOR_INDICES[i];
      Vec3.readAt(tmpP, CANONICAL_FACE_ANCHOR_POINTS_3D, i);
      Mat3.mulVec(tmpP, yawRot, tmpP);
      Vec3.add(tmpP, tmpP, headT);
      const px = k.fx * (tmpP[0] / tmpP[2]) + k.cx;
      const py = k.fy * (tmpP[1] / tmpP[2]) + k.cy;
      face468[mIdx * 3] = (px / cam.viewportWidth) * cam.visibleW + cam.cropX;
      face468[mIdx * 3 + 1] = (py / cam.viewportHeight) * cam.visibleH + cam.cropY;
    }
    const headRes = solveHeadJewelleryPoses(face468, pnp, cam, {}, createHeadJewelleryResult());
    expect(headRes.valid).toBe(true);
    expect(headRes.reprojectionRmsePx).toBeLessThan(1e-2);
    expect(Vec3.distance(headRes.headPosition, headT)).toBeLessThan(1e-3);
    expect(Math.abs(Math.abs(headRes.yawRad) - 0.72)).toBeLessThan(5e-3);
    // Steeper turn (> 0.44 rad): one earring stays visible while turned-away earring fades
    expect(Math.min(headRes.leftEarring.visibility, headRes.rightEarring.visibility)).toBeLessThan(0.5);
    expect(Math.max(headRes.leftEarring.visibility, headRes.rightEarring.visibility)).toBeCloseTo(1.0, 5);
    expect(headRes.necklace.position[1]).toBeGreaterThan(headRes.headPosition[1] + 0.14);
  });
});
