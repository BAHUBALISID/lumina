import type { Mat3, Mat4, Vec3 } from '../math/index.js';

/** Standard pinhole intrinsics in cropped viewport pixels (compatible with `lumina/pnp`). */
export interface CameraIntrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
}

/** Pre-allocated `object-fit: cover` viewport mapping and cropped intrinsics state. */
export interface CoverCropState {
  videoWidth: number;
  videoHeight: number;
  viewportWidth: number;
  viewportHeight: number;
  coverScale: number;
  cropX: number;
  cropY: number;
  visibleW: number;
  visibleH: number;
  mirrored: boolean;
  readonly intrinsics: CameraIntrinsics;
}

/** Landmark storage accepted across `lumina/camera` and `lumina/anchors`. */
export type LandmarkList = Float32Array | ArrayLike<{ x: number; y: number; z?: number }>;

/** Allocate a persistent `CoverCropState` once at initialization for zero-alloc updates. */
export function createCoverCropState(): CoverCropState {
  return {
    videoWidth: 1280,
    videoHeight: 720,
    viewportWidth: 1280,
    viewportHeight: 720,
    coverScale: 1,
    cropX: 0,
    cropY: 0,
    visibleW: 1,
    visibleH: 1,
    mirrored: false,
    intrinsics: { fx: 1000, fy: 1000, cx: 640, cy: 360 },
  };
}

/**
 * Estimate cropped viewport pinhole intrinsics from vertical camera FOV.
 * Zero heap allocations when `out` is provided.
 */
export function estimateIntrinsicsFromFov(
  fovYDeg: number,
  viewportWidth: number,
  viewportHeight: number,
  videoWidth = viewportWidth,
  videoHeight = viewportHeight,
  isRadians = false,
  out: CameraIntrinsics = { fx: 0, fy: 0, cx: 0, cy: 0 },
): CameraIntrinsics {
  const fovRad = isRadians ? fovYDeg : (fovYDeg * Math.PI) / 180;
  const clamped = fovRad < 0.1 ? 0.1 : fovRad > 2.8 ? 2.8 : fovRad;
  const fVideo = (0.5 * videoHeight) / Math.tan(0.5 * clamped);
  const scaleX = viewportWidth / Math.max(1, videoWidth);
  const scaleY = viewportHeight / Math.max(1, videoHeight);
  const coverScale = scaleX > scaleY ? scaleX : scaleY;
  const f = fVideo * coverScale;
  out.fx = f;
  out.fy = f;
  out.cx = viewportWidth * 0.5;
  out.cy = viewportHeight * 0.5;
  return out;
}

/**
 * Compute exact `object-fit: cover` normalized crop ratios and cropped viewport intrinsics
 * (zero heap allocations when updating an existing `CoverCropState`).
 */
export function updateCoverCropState(
  out: CoverCropState,
  videoWidth: number,
  videoHeight: number,
  viewportWidth: number,
  viewportHeight: number,
  fovYDeg = 55,
  mirrored = false,
  isRadians = false,
): CoverCropState {
  const vw0 = videoWidth > 1 ? videoWidth : 1;
  const vh0 = videoHeight > 1 ? videoHeight : 1;
  const vw = viewportWidth > 1 ? viewportWidth : 1;
  const vh = viewportHeight > 1 ? viewportHeight : 1;

  const scaleX = vw / vw0;
  const scaleY = vh / vh0;
  const coverScale = scaleX > scaleY ? scaleX : scaleY;
  const visW = vw / (vw0 * coverScale);
  const visH = vh / (vh0 * coverScale);

  out.videoWidth = vw0;
  out.videoHeight = vh0;
  out.viewportWidth = vw;
  out.viewportHeight = vh;
  out.coverScale = coverScale;
  out.visibleW = visW;
  out.visibleH = visH;
  out.cropX = 0.5 * (1 - visW);
  out.cropY = 0.5 * (1 - visH);
  out.mirrored = mirrored;
  estimateIntrinsicsFromFov(fovYDeg, vw, vh, vw0, vh0, isRadians, out.intrinsics);
  return out;
}

/** Map a single normalized `(0..1)` video point into cropped viewport pixel `[x, y]`. */
export function mapNormalizedPointToViewport(
  outXY: Float32Array,
  normX: number,
  normY: number,
  state: CoverCropState,
  outOffset = 0,
): Float32Array {
  const nx = state.mirrored ? 1 - normX : normX;
  outXY[outOffset] = ((nx - state.cropX) / state.visibleW) * state.viewportWidth;
  outXY[outOffset + 1] = ((normY - state.cropY) / state.visibleH) * state.viewportHeight;
  return outXY;
}

/**
 * Batch-convert normalized MediaPipe landmarks (`Float32Array` or `{x, y}[]`) into cropped
 * viewport pixel `[px0, py0, ...]` ready for `PnPSolver` (`0` heap allocations).
 */
export function mapNormalizedToViewport(
  outPxXY: Float32Array,
  landmarks: LandmarkList,
  count: number,
  state: CoverCropState,
  stride = 3,
): Float32Array {
  const isFlat = landmarks instanceof Float32Array;
  const invW = state.viewportWidth / state.visibleW;
  const invH = state.viewportHeight / state.visibleH;
  const cxCrop = state.cropX;
  const cyCrop = state.cropY;
  const mir = state.mirrored;

  for (let i = 0; i < count; i++) {
    let nx: number;
    let ny: number;
    if (isFlat) {
      const o = i * stride;
      nx = landmarks[o];
      ny = landmarks[o + 1];
    } else {
      const pt = landmarks[i];
      nx = pt.x;
      ny = pt.y;
    }
    const o2 = i << 1;
    outPxXY[o2] = ((mir ? 1 - nx : nx) - cxCrop) * invW;
    outPxXY[o2 + 1] = (ny - cyCrop) * invH;
  }
  return outPxXY;
}

/** Unproject a cropped viewport pixel `(px, py)` into an OpenCV-convention unit camera ray. */
export function unprojectViewportToRay(
  outRay: Vec3,
  px: number,
  py: number,
  intrinsics: CameraIntrinsics,
): Vec3 {
  const x = (px - intrinsics.cx) / intrinsics.fx;
  const y = (py - intrinsics.cy) / intrinsics.fy;
  const inv = 1 / Math.sqrt(x * x + y * y + 1);
  outRay[0] = x * inv;
  outRay[1] = y * inv;
  outRay[2] = inv;
  return outRay;
}

function toThreeRigid(
  outMat4: Mat4,
  m: Float32Array,
  stride: number,
  t: Float32Array,
  tOff: number,
  mirrorX: boolean,
): Mat4 {
  const s = mirrorX ? 1 : -1;
  const c1 = stride;
  const c2 = stride * 2;
  outMat4[0] = m[0];
  outMat4[1] = m[1] * s;
  outMat4[2] = m[2] * s;
  outMat4[3] = 0;

  outMat4[4] = m[c1] * s;
  outMat4[5] = m[c1 + 1];
  outMat4[6] = m[c1 + 2];
  outMat4[7] = 0;

  outMat4[8] = m[c2] * s;
  outMat4[9] = m[c2 + 1];
  outMat4[10] = m[c2 + 2];
  outMat4[11] = 0;

  outMat4[12] = mirrorX ? -t[tOff] : t[tOff];
  outMat4[13] = -t[tOff + 1];
  outMat4[14] = -t[tOff + 2];
  outMat4[15] = 1;
  return outMat4;
}

/**
 * Convert an OpenCV pose (`+X right, +Y down, +Z forward`) into a column-major Three.js `Mat4`
 * (`+X right, +Y up, -Z forward`). Conjugates by `C = diag(1, -1, -1)` so `det = +1` is
 * preserved. When `mirrorX` is enabled (front camera `facingMode: "user"`), applies horizontal
 * mirror `diag(-1, 1, 1)` on both translation and conjugation so backface winding never inverts.
 */
export function openCvPoseToThreeMat4(
  outMat4: Mat4,
  rCv: Mat3,
  tCv: Vec3,
  mirrorX = false,
): Mat4 {
  return toThreeRigid(outMat4, rCv, 3, tCv, 0, mirrorX);
}

/** Convert an OpenCV column-major `Mat4` (such as `PnPResult.worldToCamera`) into Three.js `Mat4`. */
export function openCvMat4ToThreeMat4(
  outMat4: Mat4,
  cvMat4: Mat4,
  mirrorX = false,
): Mat4 {
  return toThreeRigid(outMat4, cvMat4, 4, cvMat4, 12, mirrorX);
}
