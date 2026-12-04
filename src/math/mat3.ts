import { Quat } from './quat.js';
import { Vec3 } from './vec3.js';

const Q_TMP = new Float32Array(4);
const M3_X = new Float32Array(3);
const M3_Y = new Float32Array(3);
const M3_Z = new Float32Array(3);

/**
 * Column-major 3x3 matrix stored as a `Float32Array(9)`.
 * Element `(row, col)` resides at index `col * 3 + row`.
 */
export type Mat3 = Float32Array;

export const Mat3 = {
  /** Allocate a new 3x3 identity matrix (initialization only). */
  create(): Mat3 {
    const out = new Float32Array(9);
    out[0] = out[4] = out[8] = 1;
    return out;
  },

  identity(out: Mat3): Mat3 {
    out.fill(0, 0, 9);
    out[0] = out[4] = out[8] = 1;
    return out;
  },

  zero(out: Mat3): Mat3 {
    out.fill(0, 0, 9);
    return out;
  },

  copy(out: Mat3, a: Mat3): Mat3 {
    for (let i = 0; i < 9; i++) out[i] = a[i];
    return out;
  },

  /** Populate from column-major scalar arguments. */
  set(
    out: Mat3,
    c0r0: number,
    c0r1: number,
    c0r2: number,
    c1r0: number,
    c1r1: number,
    c1r2: number,
    c2r0: number,
    c2r1: number,
    c2r2: number,
  ): Mat3 {
    out[0] = c0r0;
    out[1] = c0r1;
    out[2] = c0r2;
    out[3] = c1r0;
    out[4] = c1r1;
    out[5] = c1r2;
    out[6] = c2r0;
    out[7] = c2r1;
    out[8] = c2r2;
    return out;
  },

  /** Populate from row-major human-readable arguments into column-major storage. */
  setRowMajor(
    out: Mat3,
    r0c0: number,
    r0c1: number,
    r0c2: number,
    r1c0: number,
    r1c1: number,
    r1c2: number,
    r2c0: number,
    r2c1: number,
    r2c2: number,
  ): Mat3 {
    out[0] = r0c0;
    out[1] = r1c0;
    out[2] = r2c0;
    out[3] = r0c1;
    out[4] = r1c1;
    out[5] = r2c1;
    out[6] = r0c2;
    out[7] = r1c2;
    out[8] = r2c2;
    return out;
  },

  add(out: Mat3, a: Mat3, b: Mat3): Mat3 {
    for (let i = 0; i < 9; i++) out[i] = a[i] + b[i];
    return out;
  },

  sub(out: Mat3, a: Mat3, b: Mat3): Mat3 {
    for (let i = 0; i < 9; i++) out[i] = a[i] - b[i];
    return out;
  },

  scale(out: Mat3, a: Mat3, s: number): Mat3 {
    for (let i = 0; i < 9; i++) out[i] = a[i] * s;
    return out;
  },

  /** Alias-safe column-major product `out = a * b`. */
  mul(out: Mat3, a: Mat3, b: Mat3): Mat3 {
    return mul3(out, a, b, 1, 3, 1, 3);
  },

  /** Alias-safe `out = a^T * b`. */
  mulTransposeLeft(out: Mat3, a: Mat3, b: Mat3): Mat3 {
    return mul3(out, a, b, 3, 1, 1, 3);
  },

  /** Alias-safe `out = a * b^T` (commonly needed in EKF covariance `F * P * F^T`). */
  mulTransposeRight(out: Mat3, a: Mat3, b: Mat3): Mat3 {
    return mul3(out, a, b, 1, 3, 3, 1);
  },

  mulVec(out: Vec3, m: Mat3, v: Vec3): Vec3 {
    return Vec3.transformMat3(out, v, m);
  },

  transpose(out: Mat3, a: Mat3): Mat3 {
    if (out === a) {
      const a01 = a[3];
      const a02 = a[6];
      const a12 = a[7];
      out[3] = a[1];
      out[6] = a[2];
      out[7] = a[5];
      out[1] = a01;
      out[2] = a02;
      out[5] = a12;
      return out;
    }
    out[0] = a[0];
    out[1] = a[3];
    out[2] = a[6];
    out[3] = a[1];
    out[4] = a[4];
    out[5] = a[7];
    out[6] = a[2];
    out[7] = a[5];
    out[8] = a[8];
    return out;
  },

  determinant(a: Mat3): number {
    const a00 = a[0], a10 = a[1], a20 = a[2];
    const a01 = a[3], a11 = a[4], a21 = a[5];
    const a02 = a[6], a12 = a[7], a22 = a[8];
    return (
      a00 * (a11 * a22 - a12 * a21) +
      a10 * (a02 * a21 - a01 * a22) +
      a20 * (a01 * a12 - a02 * a11)
    );
  },

  /** Alias-safe inverse. Returns `false` (leaving `out` untouched) when singular. */
  invert(out: Mat3, a: Mat3): boolean {
    const a00 = a[0], a10 = a[1], a20 = a[2];
    const a01 = a[3], a11 = a[4], a21 = a[5];
    const a02 = a[6], a12 = a[7], a22 = a[8];

    const c00 = a11 * a22 - a12 * a21;
    const c10 = a02 * a21 - a01 * a22;
    const c20 = a01 * a12 - a02 * a11;

    const det = a00 * c00 + a10 * c10 + a20 * c20;
    if (Math.abs(det) <= 1e-12) return false;
    const invDet = 1 / det;

    out[0] = c00 * invDet;
    out[1] = (a12 * a20 - a10 * a22) * invDet;
    out[2] = (a10 * a21 - a11 * a20) * invDet;

    out[3] = c10 * invDet;
    out[4] = (a00 * a22 - a02 * a20) * invDet;
    out[5] = (a01 * a20 - a00 * a21) * invDet;

    out[6] = c20 * invDet;
    out[7] = (a02 * a10 - a00 * a12) * invDet;
    out[8] = (a00 * a11 - a01 * a10) * invDet;
    return true;
  },

  /** Skew-symmetric cross-product matrix `[v]_x` such that `[v]_x * u = v x u`. */
  skew(out: Mat3, v: Vec3): Mat3 {
    const x = v[0];
    const y = v[1];
    const z = v[2];
    out[0] = 0;
    out[1] = z;
    out[2] = -y;
    out[3] = -z;
    out[4] = 0;
    out[5] = x;
    out[6] = y;
    out[7] = -x;
    out[8] = 0;
    return out;
  },

  /** Accumulate `out += weight * a * b^T` for covariance matrix assembly. */
  addOuterProduct(out: Mat3, a: Vec3, b: Vec3, weight = 1): Mat3 {
    const ax = a[0] * weight;
    const ay = a[1] * weight;
    const az = a[2] * weight;
    const bx = b[0];
    const by = b[1];
    const bz = b[2];
    out[0] += ax * bx;
    out[1] += ay * bx;
    out[2] += az * bx;
    out[3] += ax * by;
    out[4] += ay * by;
    out[5] += az * by;
    out[6] += ax * bz;
    out[7] += ay * bz;
    out[8] += az * bz;
    return out;
  },

  /** Convert unit quaternion `[x, y, z, w]` to rotation matrix `Mat3`. */
  fromQuat(out: Mat3, q: Float32Array): Mat3 {
    const x = q[0];
    const y = q[1];
    const z = q[2];
    const w = q[3];
    const x2 = x + x;
    const y2 = y + y;
    const z2 = z + z;
    const xx = x * x2;
    const xy = x * y2;
    const xz = x * z2;
    const yy = y * y2;
    const yz = y * z2;
    const zz = z * z2;
    const wx = w * x2;
    const wy = w * y2;
    const wz = w * z2;

    out[0] = 1 - (yy + zz);
    out[1] = xy + wz;
    out[2] = xz - wy;

    out[3] = xy - wz;
    out[4] = 1 - (xx + zz);
    out[5] = yz + wx;

    out[6] = xz + wy;
    out[7] = yz - wx;
    out[8] = 1 - (xx + yy);
    return out;
  },

  /**
   * Exponential map `exp([omega]_x)` from Lie algebra `so(3)` to `SO(3)`
   * using Rodrigues' formula with Taylor series near theta = 0.
   */
  expSO3(out: Mat3, omega: Vec3): Mat3 {
    const wx = omega[0];
    const wy = omega[1];
    const wz = omega[2];
    const thetaSq = wx * wx + wy * wy + wz * wz;

    let A: number;
    let B: number;
    if (thetaSq < 1e-8) {
      A = 1 - thetaSq / 6 + (thetaSq * thetaSq) / 120;
      B = 0.5 - thetaSq / 24 + (thetaSq * thetaSq) / 720;
    } else {
      const theta = Math.sqrt(thetaSq);
      A = Math.sin(theta) / theta;
      B = (1 - Math.cos(theta)) / thetaSq;
    }

    const wx2 = wx * wx;
    const wy2 = wy * wy;
    const wz2 = wz * wz;
    const wxyB = wx * wy * B;
    const wxzB = wx * wz * B;
    const wyzB = wy * wz * B;
    const wxA = wx * A;
    const wyA = wy * A;
    const wzA = wz * A;

    out[0] = 1 - B * (wy2 + wz2);
    out[1] = wzA + wxyB;
    out[2] = -wyA + wxzB;

    out[3] = -wzA + wxyB;
    out[4] = 1 - B * (wx2 + wz2);
    out[5] = wxA + wyzB;

    out[6] = wyA + wxzB;
    out[7] = -wxA + wyzB;
    out[8] = 1 - B * (wx2 + wy2);
    return out;
  },

  /**
   * Logarithmic map `log(R)` from `SO(3)` rotation matrix to `so(3)` axis-angle vector.
   * Handles both small-angle and pi-rotation singularities.
   */
  logSO3(out: Vec3, r: Mat3): Vec3 {
    const r00 = r[0], r10 = r[1], r20 = r[2];
    const r01 = r[3], r11 = r[4], r21 = r[5];
    const r02 = r[6], r12 = r[7], r22 = r[8];

    const trace = r00 + r11 + r22;
    let cosTheta = 0.5 * (trace - 1);
    if (cosTheta > 1) cosTheta = 1;
    else if (cosTheta < -1) cosTheta = -1;

    const sx = 0.5 * (r21 - r12);
    const sy = 0.5 * (r02 - r20);
    const sz = 0.5 * (r10 - r01);
    const sinTheta = Math.sqrt(sx * sx + sy * sy + sz * sz);

    if (cosTheta > -0.9999 && sinTheta < 1e-4) {
      // Near identity: atan2(sinTheta, cosTheta) / sinTheta = 1 + sinTheta^2 / 6
      const scale = 1 + (sinTheta * sinTheta) / 6;
      out[0] = sx * scale;
      out[1] = sy * scale;
      out[2] = sz * scale;
      return out;
    }

    if (cosTheta <= -0.9999) {
      return Quat.log(out, Quat.fromMat3(Q_TMP, r));
    }

    const theta = Math.atan2(sinTheta, cosTheta);
    const scale = theta / sinTheta;
    out[0] = sx * scale;
    out[1] = sy * scale;
    out[2] = sz * scale;
    return out;
  },

  /** Re-orthonormalize columns via modified Gram-Schmidt preserving right-handed det = +1. */
  orthonormalize(out: Mat3, a: Mat3): Mat3 {
    Vec3.set(M3_X, a[0], a[1], a[2]);
    if (Vec3.lengthSq(M3_X) <= 1e-24) return Mat3.identity(out);
    Vec3.normalize(M3_X, M3_X);
    Vec3.set(M3_Y, a[3], a[4], a[5]);
    Vec3.addScaled(M3_Y, M3_Y, M3_X, -Vec3.dot(M3_X, M3_Y));
    if (Vec3.lengthSq(M3_Y) <= 1e-24) return Mat3.identity(out);
    Vec3.normalize(M3_Y, M3_Y);
    Vec3.cross(M3_Z, M3_X, M3_Y);
    return Mat3.set(out, M3_X[0], M3_X[1], M3_X[2], M3_Y[0], M3_Y[1], M3_Y[2], M3_Z[0], M3_Z[1], M3_Z[2]);
  },
} as const;

const M3_TMP = new Float32Array(9);

function mul3(
  out: Mat3,
  a: Mat3,
  b: Mat3,
  ra: number,
  ca: number,
  rb: number,
  cb: number,
): Mat3 {
  for (let c = 0; c < 3; c++) {
    const bc = c * cb;
    const b0 = b[bc], b1 = b[rb + bc], b2 = b[2 * rb + bc];
    for (let r = 0; r < 3; r++) {
      const ar = r * ra;
      M3_TMP[c * 3 + r] = a[ar] * b0 + a[ar + ca] * b1 + a[ar + 2 * ca] * b2;
    }
  }
  for (let i = 0; i < 9; i++) out[i] = M3_TMP[i];
  return out;
}
