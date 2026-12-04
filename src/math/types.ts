/** Default single-precision geometric tolerance. */
export const EPSILON = 1e-6;

/** Squared epsilon tolerance for norm-squared comparisons. */
export const EPSILON_SQ = 1e-12;

export const PI = Math.PI;
export const TWO_PI = Math.PI * 2;
export const HALF_PI = Math.PI * 0.5;
export const DEG2RAD = Math.PI / 180;
export const RAD2DEG = 180 / Math.PI;

/** Contiguous single-precision float buffer used for zero-allocation math views. */
export type FloatBuffer = Float32Array;
