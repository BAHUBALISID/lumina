# lumina

Ultra-lightweight, zero-dependency, zero-allocation TypeScript engine for WebAR, WebXR, and Three.js — designed to deliver ARKit/ARCore-class lighting, pose stability, plane solving, PnP estimation, and depth occlusion strictly under a **1 ms CPU frame budget**.

## Architecture & Roadmap

- `lumina/math` — **Zero-Allocation Math Kernel** (`Vec3`, `Mat3`, `Mat4`, `Quat`, `Jacobi3x3`) *(implemented)*
- `lumina/lighting` — **Spherical Harmonics Lighting** (L2 9-coeff SH from downsampled 32×32 frame + EMA + GLSL ES 3.00 irradiance & shadow catcher) *(Module 1)*
- `lumina/pose` — **6-DoF Pose Stabilizer** (SE(3) Error-State EKF fusing WebXR/PnP + IMU) *(Module 2)*
- `lumina/planes` — **Fast RANSAC + Jacobi Plane Solver + 2D Monotone Chain Convex Hull** *(Module 3)*
- `lumina/pnp` — **Compact EPnP + Bounded Levenberg-Marquardt Pose Estimator** *(Module 4)*
- `lumina/occlusion` — **2-Pass Separable GPU Joint Bilateral / Guided Filter Depth Occlusion** *(Module 5)*

## Design Principles

- **Zero allocations in `update()` / `requestAnimationFrame`:** All outputs are written into caller-owned `Float32Array` buffers (`Vec3`, `Mat3`, `Mat4`, `Quat`, `Jacobi3x3Workspace`) using scalar register arithmetic so GC stays silent.
- **Native WebGL / WebXR / Three.js binary layout:** Column-major `Mat3` (`Float32Array(9)`), column-major `Mat4` (`Float32Array(16)`), and `[x, y, z, w]` `Quat` (`Float32Array(4)`).
- **Zero runtime dependencies:** `three` is strictly an optional peer dependency.

## Quick Three.js / WebXR Integration (`lumina/math`)

```ts
import * as THREE from 'three';
import { Jacobi3x3, Mat3, Mat4, Quat, Vec3 } from 'lumina/math';

const q = Quat.create(), p = Vec3.create(), invPose = Mat4.create();
const cov = Mat3.create(), jacobi = Jacobi3x3.createWorkspace(), nrm = Vec3.create();
const xrMatrix = new THREE.Matrix4(); // Reused once outside loop

function updateXRFrame(pose: XRPose, mesh: THREE.Object3D) {
  Mat4.invertRigid(invPose, pose.transform.matrix);
  Mat4.toQuatTranslation(q, p, invPose);
  Jacobi3x3.solve(jacobi, cov);
  Jacobi3x3.extractEigenvector(nrm, jacobi, 2);
  xrMatrix.fromArray(invPose).decompose(mesh.position, mesh.quaternion, mesh.scale);
}
```

## Scripts

```bash
npm run typecheck
npm run build
npm test
npm run size
npm run bench
```

## License

[MIT](./LICENSE)
