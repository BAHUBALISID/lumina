# lumina-ar

Ultra-lightweight, zero-dependency, zero-allocation TypeScript engine for WebAR, WebXR, and Three.js — delivering realistic lighting, pose stability, plane detection, PnP localization, body/jewelry anchors, and depth occlusion strictly under a **1 ms CPU frame budget**.

```bash
npm install lumina-ar
```

## Subpath Modules (Tree-Shakeable ESM & CJS)

| Subpath | Module | Role |
| --- | --- | --- |
| `lumina-ar/math` | Math Kernel | Zero-alloc `Vec3`, `Mat3`, `Mat4`, `Quat`, `Jacobi3x3` |
| `lumina-ar/lighting` | Spherical Harmonics | 32×32 LUT L2 SH probe + Equirectangular PBR envMap + GLSL irradiance & contact shadow |
| `lumina-ar/pose` | 6-DoF Stabilizer | SE(3) ES-EKF + 1-Euro `ScalarStabilizer` + tracking-loss coasting |
| `lumina-ar/planes` | Plane Solver | Early-exit adaptive RANSAC + Jacobi 3×3 eigensolver + Monotone Chain convex hull |
| `lumina-ar/pnp` | EPnP + LM | Compact EPnP (`N=1`) + planar DLT + Horn alignment + bounded SE(3) Levenberg-Marquardt |
| `lumina-ar/occlusion` | Depth & RGB Occlusion | 2-pass Joint Bilateral depth/mask refiner + anatomical body occluders + Fresnel GLSL |
| `lumina-ar/camera` | Camera & Coords | `object-fit: cover` normalized-to-viewport projection + mirror-safe OpenCV↔Three.js matrices |
| `lumina-ar/anchors` | Body & Jewellery | Hand Ring (`MCP->PIP`), Elliptical Wrist/Bangle, and 6-DoF Head/Earring/Necklace solvers |

---

## 10-Line Three.js / WebXR Snippets

### Module 1: `lumina-ar/lighting` (L2 SH + Soft Contact Shadow)
```ts
import * as THREE from 'three';
import { SHLightingEstimator, applySHToThreeCoefficients } from 'lumina-ar/lighting';

const shProbe = new SHLightingEstimator({ width: 32, height: 32, sampleHz: 12 });
const lightProbe = new THREE.LightProbe();
const keyLight = new THREE.DirectionalLight(0xffffff, 1.2);

function updateLighting(smallRgba32x32: Uint8ClampedArray, nowMs: number, dt: number) {
  shProbe.update(smallRgba32x32, nowMs, dt);
  applySHToThreeCoefficients(lightProbe.sh.coefficients, shProbe.coeffs);
  keyLight.position.set(shProbe.dominantDirection[0], shProbe.dominantDirection[1], shProbe.dominantDirection[2]);
}
```

### Module 2: `lumina-ar/pose` (6-DoF ES-EKF Pose Stabilizer)
```ts
import * as THREE from 'three';
import { Mat4, Quat, Vec3 } from 'lumina-ar/math';
import { PoseStabilizer } from 'lumina-ar/pose';

const stabilizer = new PoseStabilizer();
const rawPos = Vec3.create(), rawQuat = Quat.create();

function stabilizeXR(xrPose: XRPose, dt: number, gyro: Vec3, anchorObj: THREE.Object3D) {
  Mat4.toQuatTranslation(rawQuat, rawPos, xrPose.transform.matrix);
  stabilizer.step(rawPos, rawQuat, dt, { gyro });
  stabilizer.applyToObject3D(anchorObj);
}
```

### Module 3: `lumina-ar/planes` (RANSAC + Convex Hull Table/Floor Mesh)
```ts
import * as THREE from 'three';
import { PlaneDetector } from 'lumina-ar/planes';

const detector = new PlaneDetector({ maxPoints: 2048, distanceThreshold: 0.015 });
const planeMesh = new THREE.Mesh(new THREE.BufferGeometry());

function fitHitTestCloud(cloudXYZ: Float32Array, count: number) {
  const plane = detector.detect(cloudXYZ, count);
  if (!plane.found) return;
  planeMesh.position.set(plane.centroid[0], plane.centroid[1], plane.centroid[2]);
  planeMesh.lookAt(plane.centroid[0] + plane.normal[0], plane.centroid[1] + plane.normal[1], plane.centroid[2] + plane.normal[2]);
}
```

### Module 4: `lumina-ar/pnp` (Image Target / Marker Localization)
```ts
import * as THREE from 'three';
import { PnPSolver } from 'lumina-ar/pnp';

const pnp = new PnPSolver({ maxPoints: 64, maxIterations: 8 });
const camIntrinsics = { fx: 640, fy: 640, cx: 320, cy: 240 };

function localizeMarker(pts3D: Float32Array, pts2D: Float32Array, n: number, targetObj: THREE.Object3D) {
  const res = pnp.solve(pts3D, pts2D, camIntrinsics, n);
  if (!res.success) return;
  targetObj.matrixAutoUpdate = false;
  targetObj.matrix.fromArray(res.worldToCamera);
}
```

### Module 5: `lumina-ar/occlusion` (Separable Joint Bilateral Depth Occlusion)
```ts
import * as THREE from 'three';
import { JOINT_BILATERAL_PASS_GLSL, OCCLUSION_MASK_GLSL, OCCLUSION_VERTEX_GLSL, createSeparableOcclusionUniforms } from 'lumina-ar/occlusion';

const { horizontal, vertical } = createSeparableOcclusionUniforms(640, 480);
const passH = new THREE.RawShaderMaterial({ vertexShader: OCCLUSION_VERTEX_GLSL, fragmentShader: JOINT_BILATERAL_PASS_GLSL, uniforms: { ... } });
const passV = new THREE.RawShaderMaterial({ vertexShader: OCCLUSION_VERTEX_GLSL, fragmentShader: JOINT_BILATERAL_PASS_GLSL, uniforms: { ... } });
const maskMat = new THREE.RawShaderMaterial({ vertexShader: OCCLUSION_VERTEX_GLSL, fragmentShader: OCCLUSION_MASK_GLSL, transparent: true });
```

### Module 6: `lumina-ar/camera` (Cover-Crop Projection + OpenCV ↔ Three.js)
```ts
import { createCoverCropState, openCvPoseToThreeMat4, updateCoverCropState } from 'lumina-ar/camera';

const camState = createCoverCropState();
updateCoverCropState(camState, 1280, 720, 390, 844, 55, true); // mobile portrait selfie cover-crop

function syncAnchor(cvRot: Float32Array, cvTrans: Float32Array, targetObj: { matrix: { fromArray(a: Float32Array): unknown } }) {
  const mat4 = new Float32Array(16); // reuse persistent buffer in frame loops
  openCvPoseToThreeMat4(mat4, cvRot, cvTrans, camState.mirrored);
  targetObj.matrix.fromArray(mat4);
}
```

### Module 7: `lumina-ar/anchors` (Ring, Wrist & Head Jewellery)
```ts
import { createRingPoseResult, solveHeadJewelleryPoses, solveRingPose, solveWristPose } from 'lumina-ar/anchors';

const ringOut = createRingPoseResult();
function updateRing(lm21: Float32Array, world21: Float32Array, hand: 'left' | 'right', mesh: any) {
  solveRingPose(lm21, world21, 'ring', hand, camState, { placementOffset: 0.32 }, ringOut);
  if (!ringOut.valid) return;
  mesh.matrixAutoUpdate = false;
  mesh.matrix.fromArray(ringOut.threeMatrix);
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
