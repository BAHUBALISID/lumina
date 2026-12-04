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
  applySHToThreeCoefficients,
  downsampleRgba,
  SH_IRRADIANCE_GLSL,
  SH_SHADOW_CATCHER_FRAG_GLSL,
  SHLightingEstimator,
} from './lighting/index.js';
export type { LightingEstimatorOptions, SHProjection } from './lighting/index.js';

export { PoseStabilizer } from './pose/index.js';
export type { ImuFrame, PoseStabilizerOptions } from './pose/index.js';

export { PlaneDetector } from './planes/index.js';
export type { DetectedPlane, PlaneDetectorOptions } from './planes/index.js';

export { PnPSolver } from './pnp/index.js';
export type { CameraIntrinsics, PnPResult, PnPSolverOptions } from './pnp/index.js';

export {
  createSeparableOcclusionUniforms,
  JOINT_BILATERAL_PASS_GLSL,
  OCCLUSION_MASK_GLSL,
  OCCLUSION_VERTEX_GLSL,
  OcclusionDepthRefiner,
} from './occlusion/index.js';
export type { OcclusionOptions, OcclusionUniformDescriptor } from './occlusion/index.js';
