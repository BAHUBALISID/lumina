# lumina

Ultra-lightweight, zero-dependency, zero-allocation TypeScript engine for WebAR, WebXR, and Three.js — delivering realistic lighting, pose stability, plane detection, PnP localization, and depth occlusion strictly under a **1 ms CPU frame budget**.

## Subpath Modules (Tree-Shakeable ESM & CJS)

| Subpath | Module | Role |
| --- | --- | --- |
| `lumina/math` | Math Kernel | Zero-alloc `Vec3`, `Mat3`, `Mat4`, `Quat`, `Jacobi3x3` |
| `lumina/lighting` | Spherical Harmonics | 32×32 LUT L2 SH probe + EMA smoothing + GLSL ES 3.00 irradiance & contact shadow |
| `lumina/pose` | 6-DoF Stabilizer | SE(3) Error-State EKF (`exp`/`log` manifold) fusing WebXR/PnP + IMU |
| `lumina/planes` | Plane Solver | Early-exit adaptive RANSAC + Jacobi 3×3 eigensolver + Monotone Chain convex hull |
| `lumina/pnp` | EPnP + LM | Compact EPnP (`N=1`) + planar DLT + Horn alignment + bounded SE(3) Levenberg-Marquardt |
| `lumina/occlusion` | Depth Occlusion | 2-pass separable GLSL ES 3.00 Joint Bilateral upsampling + anti-aliased alpha mask |

---

## 10-Line Three.js / WebXR Snippets

### Module 1: `lumina/lighting` (L2 SH + Soft Contact Shadow)
```ts
import * as THREE from 'three';
import { SHLightingEstimator, applySHToThreeCoefficients } from 'lumina/lighting';

const shProbe = new SHLightingEstimator({ width: 32, height: 32, sampleHz: 12 });
const lightProbe = new THREE.LightProbe();
const keyLight = new THREE.DirectionalLight(0xffffff, 1.2);

function updateLighting(smallRgba32x32: Uint8ClampedArray, nowMs: number, dt: number) {
  shProbe.update(smallRgba32x32, nowMs, dt);
  applySHToThreeCoefficients(lightProbe.sh.coefficients, shProbe.coeffs);
  keyLight.position.set(shProbe.dominantDirection[0], shProbe.dominantDirection[1], shProbe.dominantDirection[2]);
}
```

### Module 2: `lumina/pose` (6-DoF ES-EKF Pose Stabilizer)
```ts
import * as THREE from 'three';
import { Mat4, Quat, Vec3 } from 'lumina/math';
import { PoseStabilizer } from 'lumina/pose';

const stabilizer = new PoseStabilizer();
const rawPos = Vec3.create(), rawQuat = Quat.create();

function stabilizeXR(xrPose: XRPose, dt: number, gyro: Vec3, anchorObj: THREE.Object3D) {
  Mat4.toQuatTranslation(rawQuat, rawPos, xrPose.transform.matrix);
  stabilizer.step(rawPos, rawQuat, dt, { gyro });
  stabilizer.applyToObject3D(anchorObj);
}
```

### Module 3: `lumina/planes` (RANSAC + Convex Hull Table/Floor Mesh)
```ts
import * as THREE from 'three';
import { PlaneDetector } from 'lumina/planes';

const detector = new PlaneDetector({ maxPoints: 2048, distanceThreshold: 0.015 });
const planeMesh = new THREE.Mesh(new THREE.BufferGeometry());

function fitHitTestCloud(cloudXYZ: Float32Array, count: number) {
  const plane = detector.detect(cloudXYZ, count);
  if (!plane.found) return;
  planeMesh.position.set(plane.centroid[0], plane.centroid[1], plane.centroid[2]);
  planeMesh.lookAt(plane.centroid[0] + plane.normal[0], plane.centroid[1] + plane.normal[1], plane.centroid[2] + plane.normal[2]);
}
```

### Module 4: `lumina/pnp` (Image Target / Marker Localization)
```ts
import * as THREE from 'three';
import { PnPSolver } from 'lumina/pnp';

const pnp = new PnPSolver({ maxPoints: 64, maxIterations: 8 });
const camIntrinsics = { fx: 640, fy: 640, cx: 320, cy: 240 };

function localizeMarker(pts3D: Float32Array, pts2D: Float32Array, n: number, targetObj: THREE.Object3D) {
  const res = pnp.solve(pts3D, pts2D, camIntrinsics, n);
  if (!res.success) return;
  targetObj.matrixAutoUpdate = false;
  targetObj.matrix.fromArray(res.worldToCamera);
}
```

### Module 5: `lumina/occlusion` (Separable Joint Bilateral Depth Occlusion)
```ts
import * as THREE from 'three';
import { JOINT_BILATERAL_PASS_GLSL, OCCLUSION_MASK_GLSL, OCCLUSION_VERTEX_GLSL, createSeparableOcclusionUniforms } from 'lumina/occlusion';

const { horizontal, vertical } = createSeparableOcclusionUniforms(640, 480);
const passH = new THREE.RawShaderMaterial({ vertexShader: OCCLUSION_VERTEX_GLSL, fragmentShader: JOINT_BILATERAL_PASS_GLSL, uniforms: { ... } });
const passV = new THREE.RawShaderMaterial({ vertexShader: OCCLUSION_VERTEX_GLSL, fragmentShader: JOINT_BILATERAL_PASS_GLSL, uniforms: { ... } });
const maskMat = new THREE.RawShaderMaterial({ vertexShader: OCCLUSION_VERTEX_GLSL, fragmentShader: OCCLUSION_MASK_GLSL, transparent: true });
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
