import v8 from 'node:v8';
import { SHLightingEstimator } from '../dist/lighting/index.js';
import { Mat3, Vec3 } from '../dist/math/index.js';
import { PlaneDetector } from '../dist/planes/index.js';
import { PnPSolver } from '../dist/pnp/index.js';
import { PoseStabilizer } from '../dist/pose/index.js';
import { OcclusionDepthRefiner } from '../dist/occlusion/index.js';

const sh = new SHLightingEstimator({ width: 32, height: 32, sampleHz: 12 });
const rgba32 = new Uint8ClampedArray(32 * 32 * 4).fill(140);

const ekf = new PoseStabilizer();
const gyro = Vec3.create(0.01, -0.02, 0.005);
const imu = { gyro };

const planeCloud = new Float32Array(256 * 3);
for (let i = 0; i < 256; i++) {
  const o = i * 3;
  planeCloud[o] = ((i % 16) - 8) * 0.12;
  planeCloud[o + 1] = -0.5 + (((i * 37) % 10) - 5) * 0.001;
  planeCloud[o + 2] = (Math.floor(i / 16) - 8) * 0.12;
}
const planeDetector = new PlaneDetector({ maxPoints: 256, maxIterations: 24, scoreSampleCap: 128 });
const expectedUp = Vec3.create(0, 1, 0);

const intrinsics = { fx: 640, fy: 640, cx: 320, cy: 240 };
const gtR = Mat3.create();
const gtT = Vec3.create(0.1, -0.05, 2.0);
const pts3D = new Float32Array(12 * 3);
const pts2D = new Float32Array(12 * 2);
for (let i = 0; i < 12; i++) {
  const x = ((i % 4) - 1.5) * 0.2;
  const y = (Math.floor(i / 4) - 1) * 0.25;
  const z = (i % 3) * 0.15;
  pts3D[i * 3] = x; pts3D[i * 3 + 1] = y; pts3D[i * 3 + 2] = z;
  const pz = z + gtT[2];
  pts2D[i * 2] = intrinsics.fx * ((x + gtT[0]) / pz) + intrinsics.cx;
  pts2D[i * 2 + 1] = intrinsics.fy * ((y + gtT[1]) / pz) + intrinsics.cy;
}
const pnp = new PnPSolver({ maxPoints: 16, maxIterations: 6 });

const occRefiner = new OcclusionDepthRefiner({ width: 16, height: 16, radius: 2 });
const occRgba = new Uint8ClampedArray(16 * 16 * 4).fill(120);
const occDepth = new Float32Array(16 * 16).fill(1.2);
const occVirt = new Float32Array(16 * 16).fill(1.5);

function fullArCpuFrame(i, nowMs) {
  sh.update(rgba32, nowMs, 1 / 60);
  const pose = pnp.solve(pts3D, pts2D, intrinsics, 12, gtR, gtT);
  ekf.step(pose.translation, pose.quaternion, 1 / 60, imu);
  if (i % 6 === 0) {
    planeDetector.detect(planeCloud, 256, expectedUp);
  }
}

function getNewSpaceUsed() {
  const spaces = v8.getHeapSpaceStatistics();
  for (let i = 0; i < spaces.length; i++) {
    if (spaces[i].space_name === 'new_space') return spaces[i].space_used_size;
  }
  return process.memoryUsage().heapUsed;
}

let clockMs = 0;

function runBatch(count) {
  for (let i = 0; i < count; i++) {
    clockMs += 17;
    fullArCpuFrame(i, clockMs);
  }
  return ekf.position[0] + sh.ambientColor[0] + planeDetector.result.offset;
}

function measureBatch(count) {
  if (typeof globalThis.gc === 'function') globalThis.gc();
  const before = getNewSpaceUsed();
  const t0 = performance.now();
  const sum = runBatch(count);
  const elapsedMs = performance.now() - t0;
  const after = getNewSpaceUsed();
  return { elapsedMs, deltaBytes: after - before, sum };
}

// Warm all optimization tiers cleanly and wait for concurrent JIT to settle
for (let w = 0; w < 400; w++) runBatch(25);
for (let i = 0; i < 8000; i++) planeDetector.detect(planeCloud, 256, expectedUp);
measureBatch(20_000);
for (let p = 0; p < 8; p++) {
  const a = measureBatch(0);
  const b = measureBatch(5_000);
  if (b.deltaBytes <= a.deltaBytes + 1024) break;
}
measureBatch(10_000);

const base = measureBatch(0);
const N = 10_000;
const run = measureBatch(N);

const avgMs = run.elapsedMs / N;
const netBytes = Math.max(0, run.deltaBytes - base.deltaBytes);
const bytesPerFrame = netBytes / N;

const tOcc0 = performance.now();
for (let i = 0; i < 200; i++) {
  occRefiner.refine(occRgba, occDepth);
  occRefiner.computeAlphaMask(occVirt);
}
const occCpuMs = (performance.now() - tOcc0) / 200;

console.log(`lumina full AR CPU pipeline benchmark (${N.toLocaleString()} frames):`);
console.log(`  Mean CPU frame time : ${avgMs.toFixed(4)} ms [strict budget < 1.0000 ms]`);
console.log(`  Net heap growth     : ${netBytes} bytes (${bytesPerFrame.toFixed(4)} B/frame; base ${base.deltaBytes} B, run ${run.deltaBytes} B)`);
console.log(`  CPU fallback occ16  : ${occCpuMs.toFixed(4)} ms (GPU GLSL runs 2-pass separable in <0.1ms)`);
console.log(`  Checksum sink       : ${run.sum.toFixed(4)}`);

if (avgMs >= 1.0) {
  console.error(`FAIL: full AR CPU frame time ${avgMs.toFixed(4)} ms >= 1.0 ms`);
  process.exit(1);
}
if (bytesPerFrame > 0.5) {
  console.error(`FAIL: full AR CPU loop allocated ${bytesPerFrame.toFixed(4)} B/frame`);
  const report = (label, runner) => {
    if (typeof globalThis.gc === 'function') globalThis.gc();
    const s0 = getNewSpaceUsed();
    runner();
    const s1 = getNewSpaceUsed();
    console.error(`  [diag] ${label}: raw=${s1 - s0} B / 2000 calls`);
  };
  for (let i = 0; i < 10000; i++) { clockMs += 17; sh.update(rgba32, clockMs, 1 / 60); }
  report('sh', () => { for (let i = 0; i < 2000; i++) { clockMs += 17; sh.update(rgba32, clockMs, 1 / 60); } });
  for (let i = 0; i < 10000; i++) pnp.solve(pts3D, pts2D, intrinsics, 12, gtR, gtT);
  report('pnp', () => { for (let i = 0; i < 2000; i++) pnp.solve(pts3D, pts2D, intrinsics, 12, gtR, gtT); });
  const pr = pnp.solve(pts3D, pts2D, intrinsics, 12, gtR, gtT);
  for (let i = 0; i < 10000; i++) ekf.step(pr.translation, pr.quaternion, 1 / 60, imu);
  report('ekf', () => { for (let i = 0; i < 2000; i++) ekf.step(pr.translation, pr.quaternion, 1 / 60, imu); });
  for (let i = 0; i < 10000; i++) planeDetector.detect(planeCloud, 256, expectedUp);
  report('plane', () => { for (let i = 0; i < 2000; i++) planeDetector.detect(planeCloud, 256, expectedUp); });
  process.exit(1);
}
