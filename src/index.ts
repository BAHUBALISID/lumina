export {
  DEG2RAD,
  EPSILON,
  EPSILON_SQ,
  HALF_PI,
  Jacobi3x3,
  Mat3,
  Mat4,
  PI,
  Quat,
  RAD2DEG,
  TWO_PI,
  Vec3,
} from './math/index.js';
export type { FloatBuffer, Jacobi3x3Workspace } from './math/index.js';

export {
  applyEquirectEnvToThreeTexture,
  applySHToThreeCoefficients,
  downsampleRgba,
  SH_IRRADIANCE_GLSL,
  SH_SHADOW_CATCHER_FRAG_GLSL,
  SH_TINTED_SHADOW_CATCHER_FRAG_GLSL,
  SHLightingEstimator,
  SpecularEnvMapEstimator,
  updateContactShadowUniforms,
} from './lighting/index.js';
export type {
  ContactShadowUniformTarget,
  LightingEstimatorOptions,
  SHProjection,
  SpecularEnvMapOptions,
} from './lighting/index.js';

export { PoseStabilizer, ScalarStabilizer } from './pose/index.js';
export type {
  ImuFrame,
  PoseStabilizerOptions,
  PoseVisibilityState,
  ScalarStabilizerOptions,
} from './pose/index.js';

export { PlaneDetector } from './planes/index.js';
export type { DetectedPlane, PlaneDetectorOptions } from './planes/index.js';

export { PnPSolver } from './pnp/index.js';
export type { CameraIntrinsics, PnPResult, PnPSolverOptions } from './pnp/index.js';

export {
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
} from './occlusion/index.js';
export type {
  HeadNeckOccluderState,
  OcclusionOptions,
  OcclusionUniformDescriptor,
  OccluderTransform,
  TaperedCapsuleBuffers,
} from './occlusion/index.js';

export {
  createCoverCropState,
  estimateIntrinsicsFromFov,
  mapNormalizedPointToViewport,
  mapNormalizedToViewport,
  openCvMat4ToThreeMat4,
  openCvPoseToThreeMat4,
  unprojectViewportToRay,
  updateCoverCropState,
} from './camera/index.js';
export type { CoverCropState, LandmarkList } from './camera/index.js';

export {
  CANONICAL_FACE_ANCHOR_INDICES,
  CANONICAL_FACE_ANCHOR_POINTS_3D,
  createHeadJewelleryResult,
  createRingPoseResult,
  createWristPoseResult,
  solveHeadJewelleryPoses,
  solveRingPose,
  solveWristPose,
} from './anchors/index.js';
export type {
  CameraStateInput,
  FingerName,
  Handedness,
  HeadJewelleryOptions,
  HeadJewelleryResult,
  JewelleryAnchorItem,
  RingPoseOptions,
  RingPoseResult,
  WristPoseResult,
} from './anchors/index.js';
