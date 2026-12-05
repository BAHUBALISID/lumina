import type { Mat3 } from './mat3.js';
import type { Vec3 } from './vec3.js';

const Q_V3 = new Float32Array(3);
const Q_E4 = new Float32Array(4);

/** Unit quaternion stored as a `Float32Array(4)` in `[x, y, z, w]` order. */
export type Quat = Float32Array;

export const Quat = {
  /** Allocate an identity quaternion `[0, 0, 0, 1]` (initialization only). */
  create(): Quat {
    const out = new Float32Array(4);
    out[3] = 1;
    return out;
  },

  identity(out: Quat): Quat {
    out[0] = out[1] = out[2] = 0;
    out[3] = 1;
    return out;
  },

  set(out: Quat, x: number, y: number, z: number, w: number): Quat {
    out[0] = x;
    out[1] = y;
    out[2] = z;
    out[3] = w;
    return out;
  },

  copy(out: Quat, q: Quat): Quat {
    out[0] = q[0];
    out[1] = q[1];
    out[2] = q[2];
    out[3] = q[3];
    return out;
  },

  conjugate(out: Quat, q: Quat): Quat {
    out[0] = -q[0];
    out[1] = -q[1];
    out[2] = -q[2];
    out[3] = q[3];
    return out;
  },

  dot(a: Quat, b: Quat): number {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  },

  lengthSq(q: Quat): number {
    const x = q[0], y = q[1], z = q[2], w = q[3];
    return x * x + y * y + z * z + w * w;
  },

  length(q: Quat): number {
    return Math.sqrt(Quat.lengthSq(q));
  },

  normalize(out: Quat, q: Quat): Quat {
    const x = q[0], y = q[1], z = q[2], w = q[3], lenSq = x * x + y * y + z * z + w * w;
    if (lenSq <= 1e-24) return Quat.identity(out);
    const inv = 1 / Math.sqrt(lenSq);
    out[0] = x * inv; out[1] = y * inv; out[2] = z * inv; out[3] = w * inv;
    return out;
  },

  /** Alias-safe Hamilton product `out = a * b`. */
  mul(out: Quat, a: Quat, b: Quat): Quat {
    const ax = a[0], ay = a[1], az = a[2], aw = a[3];
    const bx = b[0], by = b[1], bz = b[2], bw = b[3];
    out[0] = aw * bx + ax * bw + ay * bz - az * by;
    out[1] = aw * by - ax * bz + ay * bw + az * bx;
    out[2] = aw * bz + ax * by - ay * bx + az * bw;
    out[3] = aw * bw - ax * bx - ay * by - az * bz;
    return out;
  },

  /** Rotate 3D vector `v` by unit quaternion `q` without building a rotation matrix. */
  rotateVec3(out: Vec3, q: Quat, v: Vec3): Vec3 {
    const qx = q[0], qy = q[1], qz = q[2], qw = q[3];
    const vx = v[0], vy = v[1], vz = v[2];
    const tx = 2 * (qy * vz - qz * vy);
    const ty = 2 * (qz * vx - qx * vz);
    const tz = 2 * (qx * vy - qy * vx);
    out[0] = vx + qw * tx + (qy * tz - qz * ty);
    out[1] = vy + qw * ty + (qz * tx - qx * tz);
    out[2] = vz + qw * tz + (qx * ty - qy * tx);
    return out;
  },

  fromAxisAngle(out: Quat, axis: Vec3, angleRad: number): Quat {
    const ax = axis[0], ay = axis[1], az = axis[2];
    const norm = Math.sqrt(ax * ax + ay * ay + az * az);
    if (norm <= 1e-12) return Quat.identity(out);
    const s = angleRad / norm;
    Q_V3[0] = ax * s; Q_V3[1] = ay * s; Q_V3[2] = az * s;
    return Quat.exp(out, Q_V3);
  },

  /** Exponential map `so(3) -> SO(3)` turning a small rotation vector `omega` into unit quaternion. */
  exp(out: Quat, omega: Vec3): Quat {
    const wx = omega[0], wy = omega[1], wz = omega[2];
    const thetaSq = wx * wx + wy * wy + wz * wz;
    if (thetaSq < 1e-8) {
      const s = 0.5 - thetaSq / 48 + (thetaSq * thetaSq) / 3840;
      const w = 1 - thetaSq / 8 + (thetaSq * thetaSq) / 384;
      out[0] = wx * s;
      out[1] = wy * s;
      out[2] = wz * s;
      out[3] = w;
      return out;
    }
    const theta = Math.sqrt(thetaSq);
    const half = theta * 0.5;
    const s = Math.sin(half) / theta;
    out[0] = wx * s;
    out[1] = wy * s;
    out[2] = wz * s;
    out[3] = Math.cos(half);
    return out;
  },

  /** Logarithmic map `SO(3) -> so(3)` producing the shortest-arc rotation vector (||omega|| <= pi). */
  log(out: Vec3, q: Quat): Vec3 {
    const sign = q[3] < 0 ? -1 : 1;
    const vx = q[0] * sign;
    const vy = q[1] * sign;
    const vz = q[2] * sign;
    const vw = q[3] * sign;
    const sinHalfSq = vx * vx + vy * vy + vz * vz;
    if (sinHalfSq <= 1e-24) {
      out[0] = 0;
      out[1] = 0;
      out[2] = 0;
      return out;
    }
    const sinHalf = Math.sqrt(sinHalfSq);
    const scale =
      sinHalf < 1e-4
        ? (2 / vw) * (1 - sinHalfSq / (3 * vw * vw))
        : (2 * Math.atan2(sinHalf, vw)) / sinHalf;
    out[0] = vx * scale;
    out[1] = vy * scale;
    out[2] = vz * scale;
    return out;
  },

  /** Convert column-major 3x3 (stride `3`) or upper-3x3 of 4x4 (stride `4`) matrix `m` into unit quaternion. */
  fromMat3(out: Quat, m: Mat3, colStride = 3): Quat {
    const c1 = colStride;
    const c2 = colStride * 2;
    const m00 = m[0], m10 = m[1], m20 = m[2];
    const m01 = m[c1], m11 = m[c1 + 1], m21 = m[c1 + 2];
    const m02 = m[c2], m12 = m[c2 + 1], m22 = m[c2 + 2];
    const trace = m00 + m11 + m22;

    let x = m21 - m12, y = m02 - m20, z = m10 - m01, w = 1 + trace, s = w;
    if (trace <= 0) {
      if (m00 >= m11 && m00 >= m22) {
        s = 1 + m00 - m11 - m22; x = s; y = m01 + m10; z = m02 + m20; w = m21 - m12;
      } else if (m11 >= m22) {
        s = 1 + m11 - m00 - m22; x = m01 + m10; y = s; z = m12 + m21; w = m02 - m20;
      } else {
        s = 1 + m22 - m00 - m11; x = m02 + m20; y = m12 + m21; z = s; w = m10 - m01;
      }
    }
    const k = 0.5 / Math.sqrt(s > 1e-12 ? s : 1e-12);
    out[0] = x * k; out[1] = y * k; out[2] = z * k; out[3] = w * k;
    return Quat.normalize(out, out);
  },

  /** Shortest-arc normalized linear interpolation. */
  nlerp(out: Quat, a: Quat, b: Quat, t: number): Quat {
    const sign = Quat.dot(a, b) < 0 ? -1 : 1;
    for (let i = 0; i < 4; i++) out[i] = a[i] + (b[i] * sign - a[i]) * t;
    return Quat.normalize(out, out);
  },

  /** Shortest-arc spherical linear interpolation with nlerp fallback when cos(theta) -> 1. */
  slerp(out: Quat, a: Quat, b: Quat, t: number): Quat {
    let cosHalf = Quat.dot(a, b);
    if (cosHalf > 0.9995 || cosHalf < -0.9995) return Quat.nlerp(out, a, b, t);
    const sign = cosHalf < 0 ? -1 : 1;
    cosHalf *= sign;
    const halfTheta = Math.acos(Math.min(1, cosHalf));
    const invSin = 1 / Math.sin(halfTheta);
    const w0 = Math.sin((1 - t) * halfTheta) * invSin;
    const w1 = sign * Math.sin(t * halfTheta) * invSin;
    for (let i = 0; i < 4; i++) out[i] = a[i] * w0 + b[i] * w1;
    return out;
  },

  /** Geodesic rotation angle between two unit quaternions in radians `[0, pi]`. */
  angularDistance(a: Quat, b: Quat): number {
    Quat.mul(Q_E4, Quat.conjugate(Q_E4, a), b);
    const im = Math.sqrt(Q_E4[0] * Q_E4[0] + Q_E4[1] * Q_E4[1] + Q_E4[2] * Q_E4[2]);
    return 2 * Math.atan2(im, Math.abs(Q_E4[3]));
  },
} as const;
