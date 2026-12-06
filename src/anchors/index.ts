import {
  type CameraIntrinsics,
  type CoverCropState,
  type LandmarkList,
  openCvPoseToThreeMat4,
} from '../camera/index.js';
import { Mat3, Mat4, Quat, Vec3 } from '../math/index.js';
import {
  computeHeadNeckOccluders,
  createHeadNeckOccluderState,
  createOccluderTransform,
  type HeadNeckOccluderState,
  type OccluderTransform,
  updateSegmentOccluderTransform,
} from '../occlusion/index.js';
import type { PnPSolver } from '../pnp/index.js';

export type FingerName = 'thumb' | 'index' | 'middle' | 'ring' | 'pinky';
export type Handedness = 'left' | 'right' | 'Left' | 'Right';
export type CameraStateInput = CoverCropState | CameraIntrinsics;

export interface RingPoseOptions {
  /** Normalized placement offset from MCP toward PIP (default: `0.32`). */
  placementOffset?: number;
  /** Override base radius multiplier (default: `1.0`). */
  radiusScale?: number;
}

export interface RingPoseResult {
  valid: boolean;
  finger: FingerName;
  handedness: 'left' | 'right';
  /** Ring center in OpenCV camera coordinates (`+X right, +Y down, +Z forward`). */
  readonly position: Vec3;
  /** Ring orientation in OpenCV coordinates (`Y`: bone axis MCP->PIP, `Z`: dorsal normal). */
  readonly quaternion: Quat;
  readonly rotation: Mat3;
  /** Ready-to-apply column-major Three.js matrix (`+Y up, -Z forward`, mirror-safe). */
  readonly threeMatrix: Mat4;
  /** Tapered proximal phalanx occluder transform (OpenCV space). */
  readonly occluder: OccluderTransform;
  /** Tapered proximal phalanx occluder `Mat4` converted to Three.js coordinates. */
  readonly occluderThreeMatrix: Mat4;
  readonly fingerRadius: number;
  readonly phalanxLength: number;
  readonly metrics: Float64Array;
  readonly mcpPosition: Vec3;
  readonly pipPosition: Vec3;
  readonly palmNormal: Vec3;
}

export interface WristPoseResult {
  valid: boolean;
  handedness: 'left' | 'right';
  readonly position: Vec3;
  readonly quaternion: Quat;
  readonly rotation: Mat3;
  readonly threeMatrix: Mat4;
  readonly occluder: OccluderTransform;
  readonly occluderThreeMatrix: Mat4;
  /** Major wrist half-width radius across pinky-to-thumb axis (meters). */
  readonly radiusX: number;
  /** Minor wrist half-thickness along dorsal-palmar axis (meters). */
  readonly radiusZ: number;
  /** Elliptical aspect ratio `radiusZ / radiusX` (~0.69). */
  readonly ellipticityRatio: number;
  readonly palmWidth: number;
  readonly metrics: Float64Array;
  readonly forearmAxis: Vec3;
  readonly palmNormal: Vec3;
}

export interface JewelleryAnchorItem {
  readonly position: Vec3;
  readonly quaternion: Quat;
  readonly threeMatrix: Mat4;
  /** Visibility factor in `[0..1]` (`0` when occluded behind turned head). */
  readonly visibility: number;
  readonly metrics: Float64Array;
}

export interface HeadJewelleryOptions {
  /** Downward drop below ear tragion to earlobe hole in meters (default: `0.022`). */
  earlobeDropMeters?: number;
  /** Outward offset from cheek/tragion edge in meters (default: `0.004`). */
  earOutwardMeters?: number;
  /** Vertical drop from chin landmark `152` to necklace pendant center (default: `0.078`). */
  necklaceDropBelowChin?: number;
  /** Backward anatomical depth offset along head `+Z` into collarbone curve (default: `0.048`). */
  necklaceDepthOffset?: number;
  /** Apply horizontal front-camera reflection to Three.js output matrices (`false` if 2D already mirrored). */
  mirrorThreeX?: boolean;
  initRotation?: Mat3;
  initTranslation?: Vec3;
}

export interface HeadJewelleryResult {
  valid: boolean;
  readonly yawRad: number;
  readonly pitchRad: number;
  readonly rollRad: number;
  readonly reprojectionRmsePx: number;
  readonly metrics: Float64Array;
  readonly headPosition: Vec3;
  readonly headQuaternion: Quat;
  readonly headRotation: Mat3;
  readonly headThreeMatrix: Mat4;
  readonly leftEarring: JewelleryAnchorItem;
  readonly rightEarring: JewelleryAnchorItem;
  readonly necklace: JewelleryAnchorItem;
  readonly occluders: HeadNeckOccluderState;
}

/** Canonical MediaPipe FaceMesh 468 landmark IDs used for rigid 6-DoF PnP head pose. */
export const CANONICAL_FACE_ANCHOR_INDICES = new Uint16Array([1, 6, 152, 33, 263, 234, 454]);

/** Canonical metric 3D face anchor coordinates (OpenCV frame: `+X right, +Y down, +Z into head`). */
export const CANONICAL_FACE_ANCHOR_POINTS_3D = new Float32Array([
  0.0, 0.015, -0.025,    // 1: Nose tip
  0.0, -0.028, 0.005,    // 6: Nose bridge
  0.0, 0.088, 0.020,     // 152: Chin
  -0.046, -0.022, 0.028, // 33: Image-left eye outer corner
  0.046, -0.022, 0.028,  // 263: Image-right eye outer corner
  -0.072, 0.006, 0.078,  // 234: Image-left cheek / tragion
  0.072, 0.006, 0.078,   // 454: Image-right cheek / tragion
]);

const FINGER_BONES: Record<FingerName, readonly [number, number, number, number]> = {
  thumb: [2, 3, 0.28, 0.135],
  index: [5, 6, 0.24, 0.118],
  middle: [9, 10, 0.235, 0.120],
  ring: [13, 14, 0.24, 0.112],
  pinky: [17, 18, 0.25, 0.095],
};

// Persistent scratch buffers (zero allocations in hot loops)
const AN_R = [Vec3.create(), Vec3.create(), Vec3.create(), Vec3.create(), Vec3.create()];
const AN_W = [Vec3.create(), Vec3.create(), Vec3.create(), Vec3.create(), Vec3.create()];
const AN_P = [Vec3.create(), Vec3.create(), Vec3.create(), Vec3.create(), Vec3.create()];
const AN_V1 = Vec3.create();
const AN_V2 = Vec3.create();
const AN_AX = Vec3.create();
const AN_AY = Vec3.create();
const AN_AZ = Vec3.create();
const AN_TMP_R = Mat3.create();
const AN_FACE_2D = new Float32Array(7 * 2);
const AN_CAM = new Float64Array(14); // [fx, fy, cx, cy, visW, visH, cropX, cropY, mirrored, pairDepth, lx, ly, lz, vis]

const DEFAULT_RING_RESULT = createRingPoseResult();
const DEFAULT_WRIST_RESULT = createWristPoseResult();
const DEFAULT_HEAD_RESULT = createHeadJewelleryResult();

export function createRingPoseResult(): RingPoseResult {
  const metrics = new Float64Array([0.009, 0.036]);
  return {
    valid: false,
    finger: 'ring',
    handedness: 'right',
    position: Vec3.create(),
    quaternion: Quat.create(),
    rotation: Mat3.create(),
    threeMatrix: Mat4.create(),
    occluder: createOccluderTransform(),
    occluderThreeMatrix: Mat4.create(),
    metrics,
    get fingerRadius() { return metrics[0]; },
    get phalanxLength() { return metrics[1]; },
    mcpPosition: Vec3.create(),
    pipPosition: Vec3.create(),
    palmNormal: Vec3.create(0, 0, -1),
  };
}

export function createWristPoseResult(): WristPoseResult {
  const metrics = new Float64Array([0.032, 0.022, 0.69, 0.082]);
  return {
    valid: false,
    handedness: 'right',
    position: Vec3.create(),
    quaternion: Quat.create(),
    rotation: Mat3.create(),
    threeMatrix: Mat4.create(),
    occluder: createOccluderTransform(),
    occluderThreeMatrix: Mat4.create(),
    metrics,
    get radiusX() { return metrics[0]; },
    get radiusZ() { return metrics[1]; },
    get ellipticityRatio() { return metrics[2]; },
    get palmWidth() { return metrics[3]; },
    forearmAxis: Vec3.create(0, -1, 0),
    palmNormal: Vec3.create(0, 0, -1),
  };
}

function createAnchorItem(): JewelleryAnchorItem {
  const metrics = new Float64Array([1]);
  return {
    position: Vec3.create(),
    quaternion: Quat.create(),
    threeMatrix: Mat4.create(),
    metrics,
    get visibility() { return metrics[0]; },
  };
}

export function createHeadJewelleryResult(): HeadJewelleryResult {
  const metrics = new Float64Array([0, 0, 0, Infinity]);
  return {
    valid: false,
    metrics,
    get yawRad() { return metrics[0]; },
    get pitchRad() { return metrics[1]; },
    get rollRad() { return metrics[2]; },
    get reprojectionRmsePx() { return metrics[3]; },
    headPosition: Vec3.create(),
    headQuaternion: Quat.create(),
    headRotation: Mat3.create(),
    headThreeMatrix: Mat4.create(),
    leftEarring: createAnchorItem(),
    rightEarring: createAnchorItem(),
    necklace: createAnchorItem(),
    occluders: createHeadNeckOccluderState(),
  };
}

function resolveCamera(cam: CameraStateInput): boolean {
  if ('intrinsics' in cam) {
    const k = cam.intrinsics;
    AN_CAM[0] = k.fx; AN_CAM[1] = k.fy; AN_CAM[2] = k.cx; AN_CAM[3] = k.cy;
    AN_CAM[4] = cam.viewportWidth / cam.visibleW;
    AN_CAM[5] = cam.viewportHeight / cam.visibleH;
    AN_CAM[6] = cam.cropX;
    AN_CAM[7] = cam.cropY;
    AN_CAM[8] = cam.mirrored ? 1 : 0;
    return cam.mirrored;
  }
  AN_CAM[0] = cam.fx; AN_CAM[1] = cam.fy; AN_CAM[2] = cam.cx; AN_CAM[3] = cam.cy;
  AN_CAM[4] = cam.cx * 2; AN_CAM[5] = cam.cy * 2;
  AN_CAM[6] = 0; AN_CAM[7] = 0; AN_CAM[8] = 0;
  return false;
}

function readLandmarkPoint(out: Vec3, list: LandmarkList, idx: number, isNorm2D: boolean): void {
  let x: number, y: number, z: number;
  if (list instanceof Float32Array) {
    const o = idx * 3;
    x = list[o];
    y = list[o + 1];
    z = o + 2 < list.length ? list[o + 2] : 0;
  } else {
    const pt = list[idx];
    x = pt.x;
    y = pt.y;
    z = pt.z ?? 0;
  }
  if (!isNorm2D) {
    out[0] = x; out[1] = y; out[2] = z;
    return;
  }
  const mx = AN_CAM[8] !== 0 ? 1 - x : x;
  const px = (mx - AN_CAM[6]) * AN_CAM[4];
  const py = (y - AN_CAM[7]) * AN_CAM[5];
  out[0] = (px - AN_CAM[2]) / AN_CAM[0];
  out[1] = (py - AN_CAM[3]) / AN_CAM[1];
  out[2] = 1;
}

function solvePairDepth(ia: number, ib: number): boolean {
  const ra = AN_R[ia], rb = AN_R[ib], wa = AN_W[ia], wb = AN_W[ib];
  const dx = wb[0] - wa[0], dy = wb[1] - wa[1], dz = wb[2] - wa[2];
  const L2 = dx * dx + dy * dy + dz * dz;
  if (L2 <= 1e-10) return false;
  const ux = rb[0] - ra[0], uy = rb[1] - ra[1];
  const A = ux * ux + uy * uy;
  if (A <= 1e-8) return false;
  const vx = rb[0] * dz, vy = rb[1] * dz, vz = dz;
  const B = ux * vx + uy * vy;
  const C = vx * vx + vy * vy + vz * vz - L2;
  const disc = B * B - A * C;
  const za = disc >= 0 ? (-B + Math.sqrt(disc)) / A : Math.sqrt(L2 / A);
  if (za <= 0.05 || za >= 5.0) return false;
  AN_CAM[9] = za;
  return true;
}

function reconstructCameraPoints(
  landmarks21: LandmarkList,
  worldLandmarks21: LandmarkList,
  idxA: number,
  idxB: number,
): boolean {
  // Slots: 0=wrist(0), 1=indexMcp(5), 2=pinkyMcp(17), 3=idxA, 4=idxB
  readLandmarkPoint(AN_R[0], landmarks21, 0, true);
  readLandmarkPoint(AN_R[1], landmarks21, 5, true);
  readLandmarkPoint(AN_R[2], landmarks21, 17, true);
  readLandmarkPoint(AN_R[3], landmarks21, idxA, true);
  readLandmarkPoint(AN_R[4], landmarks21, idxB, true);

  readLandmarkPoint(AN_W[0], worldLandmarks21, 0, false);
  readLandmarkPoint(AN_W[1], worldLandmarks21, 5, false);
  readLandmarkPoint(AN_W[2], worldLandmarks21, 17, false);
  readLandmarkPoint(AN_W[3], worldLandmarks21, idxA, false);
  readLandmarkPoint(AN_W[4], worldLandmarks21, idxB, false);

  let z0Sum = 0, wSum = 0;
  if (solvePairDepth(0, 1)) {
    const sep = Math.sqrt((AN_R[1][0] - AN_R[0][0]) ** 2 + (AN_R[1][1] - AN_R[0][1]) ** 2) + 1e-4;
    z0Sum += AN_CAM[9] * sep; wSum += sep;
  }
  if (solvePairDepth(0, 2)) {
    const sep = Math.sqrt((AN_R[2][0] - AN_R[0][0]) ** 2 + (AN_R[2][1] - AN_R[0][1]) ** 2) + 1e-4;
    z0Sum += AN_CAM[9] * sep; wSum += sep;
  }
  if (solvePairDepth(3, 4)) {
    const sep = Math.sqrt((AN_R[4][0] - AN_R[3][0]) ** 2 + (AN_R[4][1] - AN_R[3][1]) ** 2) + 1e-4;
    z0Sum += (AN_CAM[9] - (AN_W[3][2] - AN_W[0][2])) * sep; wSum += sep;
  }
  if (wSum <= 1e-9) return false;

  const z0 = z0Sum / wSum;
  for (let i = 0; i < 5; i++) {
    const zRaw = z0 + (AN_W[i][2] - AN_W[0][2]);
    const zi = zRaw > 0.05 ? zRaw : 0.05;
    AN_P[i][0] = AN_R[i][0] * zi;
    AN_P[i][1] = AN_R[i][1] * zi;
    AN_P[i][2] = zi;
  }
  return true;
}

function setMat3Cols(out: Mat3, x: Vec3, y: Vec3, z: Vec3): void {
  out[0] = x[0]; out[1] = x[1]; out[2] = x[2];
  out[3] = y[0]; out[4] = y[1]; out[5] = y[2];
  out[6] = z[0]; out[7] = z[1]; out[8] = z[2];
}

function computeHandPalmNormal(out: Vec3, isLeft: boolean, mirrored: boolean): boolean {
  Vec3.sub(AN_V1, AN_P[1], AN_P[0]); // wrist -> index MCP
  Vec3.sub(AN_V2, AN_P[2], AN_P[0]); // wrist -> pinky MCP
  Vec3.cross(out, AN_V1, AN_V2);
  const lenSq = out[0] * out[0] + out[1] * out[1] + out[2] * out[2];
  if (lenSq <= 1e-12) return false;
  // Right unmirrored dorsal = -(v1 x v2); Left unmirrored dorsal = +(v1 x v2); horizontal mirror flips sign
  const sign = (isLeft ? 1 : -1) * (mirrored ? -1 : 1);
  const inv = sign / Math.sqrt(lenSq);
  out[0] *= inv; out[1] *= inv; out[2] *= inv;
  return true;
}

/**
 * Solve metric 6-DoF ring pose, left/right-corrected dorsal alignment, anatomical finger radius,
 * and tapered phalanx occluder transform from MediaPipe 21 landmarks. Zero allocations when `out`
 * (or default buffer) is reused.
 */
export function solveRingPose(
  landmarks21: LandmarkList,
  worldLandmarks21: LandmarkList,
  finger: FingerName,
  handedness: Handedness,
  cameraState: CameraStateInput,
  options?: RingPoseOptions,
  out?: RingPoseResult,
): RingPoseResult {
  const res = out !== undefined ? out : DEFAULT_RING_RESULT;
  const bone = FINGER_BONES[finger];
  const isLeft = handedness === 'left' || handedness === 'Left';
  const mirrored = resolveCamera(cameraState);
  res.valid = false;
  res.finger = finger;
  res.handedness = isLeft ? 'left' : 'right';

  if (!reconstructCameraPoints(landmarks21, worldLandmarks21, bone[0], bone[1])) return res;
  if (!computeHandPalmNormal(res.palmNormal, isLeft, mirrored)) return res;

  const mcp = AN_P[3], pip = AN_P[4];
  Vec3.copy(res.mcpPosition, mcp);
  Vec3.copy(res.pipPosition, pip);

  const placement = options?.placementOffset ?? 0.32;
  const cdx = pip[0] - mcp[0], cdy = pip[1] - mcp[1], cdz = pip[2] - mcp[2];
  res.position[0] = mcp[0] + cdx * placement;
  res.position[1] = mcp[1] + cdy * placement;
  res.position[2] = mcp[2] + cdz * placement;

  const w3 = AN_W[3], w4 = AN_W[4], w1 = AN_W[1], w2 = AN_W[2];
  const worldPhalLen = Math.sqrt((w4[0] - w3[0]) ** 2 + (w4[1] - w3[1]) ** 2 + (w4[2] - w3[2]) ** 2);
  const camPhalLen = Math.sqrt(cdx * cdx + cdy * cdy + cdz * cdz);
  const phalLen = worldPhalLen > 1e-4 ? worldPhalLen : camPhalLen;
  const palmW = Math.sqrt((w2[0] - w1[0]) ** 2 + (w2[1] - w1[1]) ** 2 + (w2[2] - w1[2]) ** 2);
  const baseRadius = (0.65 * (phalLen * bone[2]) + 0.35 * (palmW * bone[3])) * (options?.radiusScale ?? 1);
  const fRad = baseRadius > 0.004 ? baseRadius : 0.0085;
  res.metrics[0] = fRad;
  res.metrics[1] = camPhalLen;

  // Ring local frame: Y = phalanx axis (MCP->PIP), Z = dorsal normal, X = cross(Y, Z)
  if (camPhalLen <= 1e-6) return res;
  const invPh = 1 / camPhalLen;
  AN_AY[0] = cdx * invPh; AN_AY[1] = cdy * invPh; AN_AY[2] = cdz * invPh;

  const pn = res.palmNormal;
  const ndy = pn[0] * AN_AY[0] + pn[1] * AN_AY[1] + pn[2] * AN_AY[2];
  const azx = pn[0] - AN_AY[0] * ndy, azy = pn[1] - AN_AY[1] * ndy, azz = pn[2] - AN_AY[2] * ndy;
  const azLenSq = azx * azx + azy * azy + azz * azz;
  if (azLenSq <= 1e-12) return res;
  const invAz = 1 / Math.sqrt(azLenSq);
  AN_AZ[0] = azx * invAz; AN_AZ[1] = azy * invAz; AN_AZ[2] = azz * invAz;
  Vec3.cross(AN_AX, AN_AY, AN_AZ);
  Vec3.normalize(AN_AX, AN_AX);

  setMat3Cols(res.rotation, AN_AX, AN_AY, AN_AZ);
  Quat.fromMat3(res.quaternion, res.rotation);
  openCvPoseToThreeMat4(res.threeMatrix, res.rotation, res.position, false);

  res.occluder.metrics[1] = fRad * 1.08;
  res.occluder.metrics[0] = fRad * 0.92;
  res.occluder.scale[2] = 1;
  updateSegmentOccluderTransform(res.mcpPosition, res.pipPosition, res.occluder);
  openCvPoseToThreeMat4(res.occluderThreeMatrix, Mat3.fromQuat(AN_TMP_R, res.occluder.quaternion), res.occluder.position, false);

  res.valid = true;
  return res;
}

/**
 * Solve 6-DoF elliptical wrist/bangle pose from MediaPipe landmarks `(0, 5, 17)` and metric
 * world scale. Zero allocations when `out` is reused.
 */
export function solveWristPose(
  landmarks21: LandmarkList,
  worldLandmarks21: LandmarkList,
  handedness: Handedness,
  cameraState: CameraStateInput,
  out?: WristPoseResult,
): WristPoseResult {
  const res = out !== undefined ? out : DEFAULT_WRIST_RESULT;
  const isLeft = handedness === 'left' || handedness === 'Left';
  const mirrored = resolveCamera(cameraState);
  res.valid = false;
  res.handedness = isLeft ? 'left' : 'right';

  if (!reconstructCameraPoints(landmarks21, worldLandmarks21, 9, 0)) return res;
  if (!computeHandPalmNormal(res.palmNormal, isLeft, mirrored)) return res;

  const w1 = AN_W[1], w2 = AN_W[2];
  const rawPalmW = Math.sqrt((w2[0] - w1[0]) ** 2 + (w2[1] - w1[1]) ** 2 + (w2[2] - w1[2]) ** 2);
  const palmW = rawPalmW > 0.02 ? rawPalmW : 0.082;
  const radX = palmW * 0.39;
  const radZ = palmW * 0.27;
  const ellip = radZ / radX;
  res.metrics[0] = radX;
  res.metrics[1] = radZ;
  res.metrics[2] = ellip;
  res.metrics[3] = palmW;

  // Forearm axis points distally from wrist (0) toward knuckle midpoint (5 + 17)/2
  const p0 = AN_P[0], p1 = AN_P[1], p2 = AN_P[2];
  const fax = 0.5 * (p1[0] + p2[0]) - p0[0];
  const fay = 0.5 * (p1[1] + p2[1]) - p0[1];
  const faz = 0.5 * (p1[2] + p2[2]) - p0[2];
  const faLenSq = fax * fax + fay * fay + faz * faz;
  if (faLenSq <= 1e-12) return res;
  const invFa = 1 / Math.sqrt(faLenSq);
  res.forearmAxis[0] = fax * invFa;
  res.forearmAxis[1] = fay * invFa;
  res.forearmAxis[2] = faz * invFa;

  // Place bangle slightly proximal down the forearm (-0.28 * palmWidth from wrist crease 0)
  const prox = -palmW * 0.28;
  res.position[0] = p0[0] + res.forearmAxis[0] * prox;
  res.position[1] = p0[1] + res.forearmAxis[1] * prox;
  res.position[2] = p0[2] + res.forearmAxis[2] * prox;

  Vec3.copy(AN_AY, res.forearmAxis);
  const pn = res.palmNormal;
  const ndy = pn[0] * AN_AY[0] + pn[1] * AN_AY[1] + pn[2] * AN_AY[2];
  const azx = pn[0] - AN_AY[0] * ndy, azy = pn[1] - AN_AY[1] * ndy, azz = pn[2] - AN_AY[2] * ndy;
  const azLenSq = azx * azx + azy * azy + azz * azz;
  if (azLenSq <= 1e-12) return res;
  const invAz = 1 / Math.sqrt(azLenSq);
  AN_AZ[0] = azx * invAz; AN_AZ[1] = azy * invAz; AN_AZ[2] = azz * invAz;
  Vec3.cross(AN_AX, AN_AY, AN_AZ);
  Vec3.normalize(AN_AX, AN_AX);

  setMat3Cols(res.rotation, AN_AX, AN_AY, AN_AZ);
  Quat.fromMat3(res.quaternion, res.rotation);
  openCvPoseToThreeMat4(res.threeMatrix, res.rotation, res.position, false);

  // Forearm occluder from -1.1 * palmWidth up to wrist crease (0)
  const occLen = palmW * 1.1;
  AN_V1[0] = p0[0] - res.forearmAxis[0] * occLen;
  AN_V1[1] = p0[1] - res.forearmAxis[1] * occLen;
  AN_V1[2] = p0[2] - res.forearmAxis[2] * occLen;
  res.occluder.metrics[1] = radX * 1.15;
  res.occluder.metrics[0] = radX * 0.96;
  res.occluder.scale[2] = ellip;
  updateSegmentOccluderTransform(AN_V1, p0, res.occluder);
  openCvPoseToThreeMat4(res.occluderThreeMatrix, Mat3.fromQuat(AN_TMP_R, res.occluder.quaternion), res.occluder.position, false);

  res.valid = true;
  return res;
}

function setHeadAnchoredItem(
  item: JewelleryAnchorItem,
  headR: Mat3,
  headT: Vec3,
  mirrorThreeX: boolean,
): void {
  const lx = AN_CAM[10], ly = AN_CAM[11], lz = AN_CAM[12];
  item.position[0] = headT[0] + headR[0] * lx + headR[3] * ly + headR[6] * lz;
  item.position[1] = headT[1] + headR[1] * lx + headR[4] * ly + headR[7] * lz;
  item.position[2] = headT[2] + headR[2] * lx + headR[5] * ly + headR[8] * lz;
  Quat.fromMat3(item.quaternion, headR);
  openCvPoseToThreeMat4(item.threeMatrix, headR, item.position, mirrorThreeX);
  item.metrics[0] = AN_CAM[13];
}

/**
 * Solve true 6-DoF Head Pose via `PnPSolver` on 7 rigid FaceMesh anchors `(1, 6, 152, 33, 263, 234, 454)`,
 * outputting Left/Right Earring anchors (with yaw occlusion fade) and Necklace/Collarbone + Neck occluder.
 * Zero heap allocations when `out` is reused.
 */
export function solveHeadJewelleryPoses(
  faceLandmarks468: LandmarkList,
  pnpSolver: PnPSolver,
  cameraOrIntrinsics: CameraStateInput,
  options?: HeadJewelleryOptions,
  out?: HeadJewelleryResult,
): HeadJewelleryResult {
  const res = out !== undefined ? out : DEFAULT_HEAD_RESULT;
  const mirrored2D = resolveCamera(cameraOrIntrinsics);
  const k: CameraIntrinsics = 'intrinsics' in cameraOrIntrinsics ? cameraOrIntrinsics.intrinsics : cameraOrIntrinsics;
  const isFlat = faceLandmarks468 instanceof Float32Array;
  const invW = AN_CAM[4];
  const invH = AN_CAM[5];
  const cropX = AN_CAM[6];
  const cropY = AN_CAM[7];
  const hasCrop = 'intrinsics' in cameraOrIntrinsics;

  for (let i = 0; i < 7; i++) {
    const idx = CANONICAL_FACE_ANCHOR_INDICES[i];
    let x: number, y: number;
    if (isFlat) {
      const o = idx * 3;
      x = faceLandmarks468[o];
      y = faceLandmarks468[o + 1];
    } else {
      const pt = faceLandmarks468[idx];
      x = pt.x;
      y = pt.y;
    }
    const o2 = i << 1;
    if (invW > 0 && hasCrop) {
      AN_FACE_2D[o2] = ((mirrored2D ? 1 - x : x) - cropX) * invW;
      AN_FACE_2D[o2 + 1] = (y - cropY) * invH;
    } else {
      AN_FACE_2D[o2] = x;
      AN_FACE_2D[o2 + 1] = y;
    }
  }

  const pnp = pnpSolver.solve(
    CANONICAL_FACE_ANCHOR_POINTS_3D,
    AN_FACE_2D,
    k,
    7,
    options?.initRotation,
    options?.initTranslation,
  );
  res.valid = pnp.success;
  res.metrics[3] = pnp.metrics[0];
  if (!pnp.success) return res;

  const mirrorOut = options?.mirrorThreeX ?? false;
  Mat3.copy(res.headRotation, pnp.rotation);
  Vec3.copy(res.headPosition, pnp.translation);
  Quat.copy(res.headQuaternion, pnp.quaternion);
  openCvPoseToThreeMat4(res.headThreeMatrix, pnp.rotation, pnp.translation, mirrorOut);

  const fx = -pnp.rotation[6], fz = -pnp.rotation[8], fy = -pnp.rotation[7];
  const yawRad = Math.atan2(fx, -fz);
  res.metrics[0] = yawRad;
  res.metrics[1] = Math.asin(fy < -1 ? -1 : fy > 1 ? 1 : fy);
  res.metrics[2] = Math.atan2(pnp.rotation[1], pnp.rotation[4]);

  const absY = yawRad < 0 ? -yawRad : yawRad;
  let fadeVis = 1;
  if (absY >= 0.90) fadeVis = 0;
  else if (absY > 0.44) {
    const t = (absY - 0.44) / 0.46;
    fadeVis = 1 - t * t * (3 - 2 * t);
  }
  const leftVis = yawRad < 0 ? fadeVis : 1;
  const rightVis = yawRad > 0 ? fadeVis : 1;

  const earDrop = options?.earlobeDropMeters ?? 0.022;
  const earOut = options?.earOutwardMeters ?? 0.004;
  AN_CAM[10] = -0.072 - earOut; AN_CAM[11] = 0.006 + earDrop; AN_CAM[12] = 0.078; AN_CAM[13] = leftVis;
  setHeadAnchoredItem(res.leftEarring, pnp.rotation, pnp.translation, mirrorOut);
  AN_CAM[10] = 0.072 + earOut; AN_CAM[11] = 0.006 + earDrop; AN_CAM[12] = 0.078; AN_CAM[13] = rightVis;
  setHeadAnchoredItem(res.rightEarring, pnp.rotation, pnp.translation, mirrorOut);

  const neckY = 0.088 + (options?.necklaceDropBelowChin ?? 0.078);
  const neckZ = 0.020 + (options?.necklaceDepthOffset ?? 0.048);
  const cPitch = 0.9703, sPitch = -0.2419;
  AN_TMP_R[0] = pnp.rotation[0]; AN_TMP_R[1] = pnp.rotation[1]; AN_TMP_R[2] = pnp.rotation[2];
  for (let r = 0; r < 3; r++) {
    AN_TMP_R[3 + r] = pnp.rotation[3 + r] * cPitch + pnp.rotation[6 + r] * sPitch;
    AN_TMP_R[6 + r] = -pnp.rotation[3 + r] * sPitch + pnp.rotation[6 + r] * cPitch;
  }
  res.necklace.position[0] = pnp.translation[0] + pnp.rotation[3] * neckY + pnp.rotation[6] * neckZ;
  res.necklace.position[1] = pnp.translation[1] + pnp.rotation[4] * neckY + pnp.rotation[7] * neckZ;
  res.necklace.position[2] = pnp.translation[2] + pnp.rotation[5] * neckY + pnp.rotation[8] * neckZ;
  Quat.fromMat3(res.necklace.quaternion, AN_TMP_R);
  openCvPoseToThreeMat4(res.necklace.threeMatrix, AN_TMP_R, res.necklace.position, mirrorOut);
  res.necklace.metrics[0] = 1;

  computeHeadNeckOccluders(pnp.rotation, pnp.translation, res.occluders, true);
  return res;
}
