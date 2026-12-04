import v8 from 'node:v8';
import { Jacobi3x3, Mat3, Mat4, Quat, Vec3 } from '../dist/math/index.js';

// Pre-allocated persistent buffers (zero allocations during hot loop)
const qPose = Quat.create();
const qDelta = Quat.create();
const omega = Vec3.create(0.003, -0.006, 0.002);
const pos = Vec3.create(0.1, 1.5, -0.4);
const vel = Vec3.create(0.005, -0.002, 0.004);
const mPose = Mat4.create();
const mView = Mat4.create();
const rMat = Mat3.create();
const rExp = Mat3.create();
const logVec = Vec3.create();
const pWorld = Vec3.create(1.2, 0.8, -2.5);
const pCam = Vec3.create();
const cov = Mat3.setRowMajor(Mat3.create(), 2.1, 0.4, -0.2, 0.4, 1.7, 0.3, -0.2, 0.3, 0.012);
const ws = Jacobi3x3.createWorkspace();
const normal = Vec3.create();

function hotFrame() {
  Quat.exp(qDelta, omega);
  Quat.mul(qPose, qPose, qDelta);
  Quat.normalize(qPose, qPose);
  Vec3.addScaled(pos, pos, vel, 0.016);
  Mat4.fromRotationTranslation(mPose, qPose, pos);
  Mat4.invertRigid(mView, mPose);
  Mat4.toMat3(rMat, mView);
  Mat3.expSO3(rExp, omega);
  Mat3.logSO3(logVec, rExp);
  Vec3.transformMat4(pCam, pWorld, mView);
  Jacobi3x3.solve(ws, cov);
  Jacobi3x3.extractEigenvector(normal, ws, 2);
}

function getNewSpaceUsed() {
  const spaces = v8.getHeapSpaceStatistics();
  for (let i = 0; i < spaces.length; i++) {
    if (spaces[i].space_name === 'new_space') return spaces[i].space_used_size;
  }
  return process.memoryUsage().heapUsed;
}

function runBatch(count) {
  for (let i = 0; i < count; i++) {
    hotFrame();
  }
  return pCam[0] + normal[2] + logVec[1];
}

function measureBatch(count) {
  if (typeof globalThis.gc === 'function') globalThis.gc();
  const before = getNewSpaceUsed();
  const t0 = performance.now();
  const checksum = runBatch(count);
  const elapsedMs = performance.now() - t0;
  const after = getNewSpaceUsed();
  return { elapsedMs, deltaBytes: after - before, checksum };
}

// 1. Warm JIT across all optimization tiers (wait until concurrent V8 TurboFan settles)
for (let w = 0; w < 500; w++) runBatch(200);
measureBatch(50_000);
for (let p = 0; p < 8; p++) {
  const a = measureBatch(0);
  const b = measureBatch(50_000);
  if (b.deltaBytes <= a.deltaBytes + 512) break;
}
measureBatch(200_000);

// 2. Measure 0-iteration baseline vs 200,000-iteration hot loop
const base = measureBatch(0);
Quat.identity(qPose);
Vec3.set(pos, 0.1, 1.5, -0.4);

const N = 200_000;
const run = measureBatch(N);

const netAllocBytes = Math.max(0, run.deltaBytes - base.deltaBytes);
const bytesPerFrame = netAllocBytes / N;
const avgMs = run.elapsedMs / N;
const avgNs = avgMs * 1e6;

console.log(`lumina/math composite hot-frame benchmark (${N.toLocaleString()} iterations):`);
console.log(`  Total time       : ${run.elapsedMs.toFixed(2)} ms`);
console.log(`  Mean frame time  : ${avgMs.toFixed(6)} ms (${avgNs.toFixed(1)} ns/frame) [budget < 0.100000 ms]`);
console.log(`  Throughput       : ${Math.round(N / (run.elapsedMs / 1000)).toLocaleString()} frames/sec`);
console.log(`  Net heap growth  : ${netAllocBytes} bytes (${bytesPerFrame.toFixed(4)} B/frame; base ${base.deltaBytes} B, run ${run.deltaBytes} B)`);
console.log(`  Checksum sink    : ${run.checksum.toFixed(4)}`);

if (avgMs >= 0.1) {
  console.error(`FAIL: mean frame time ${avgMs.toFixed(6)} ms exceeded 0.1 ms budget`);
  process.exit(1);
}
if (bytesPerFrame > 0.01) {
  console.error(`FAIL: detected non-zero per-frame allocations (${bytesPerFrame.toFixed(4)} B/frame)`);
  process.exit(1);
}
