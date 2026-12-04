import { Mat3 } from './mat3.js';
import { Vec3 } from './vec3.js';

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
    out[0] = 0;
    out[1] = 0;
    out[2] = 0;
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
    const x = q[0], y = q[1], z = q[2], w = q[3];
    return Math.sqrt(x * x + y * y + z * z + w * w);
  },

  normalize(out: Quat, q: Quat): Quat {
    const x = q[0], y = q[1], z = q[2], w = q[3];
    const lenSq = x * x + y * y + z * z + w * w;
    if (lenSq <= 1e-24) {
      out[0] = 0;
      out[1] = 0;
      out[2] = 0;
      out[3] = 1;
      return out;
    }
    const inv = 1 / Math.sqrt(lenSq);
    out[0] = x * inv;
    out[1] = y * inv;
    out[2] = z * inv;
    out[3] = w * inv;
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
    const half = angleRad * 0.5;
    const s = Math.sin(half) / norm;
    out[0] = ax * s;
    out[1] = ay * s;
    out[2] = az * s;
    out[3] = Math.cos(half);
    return out;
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

  /** Convert column-major 3x3 rotation matrix `m` into unit quaternion using Shepperd's method. */
  fromMat3(out: Quat, m: Mat3): Quat {
    const m00 = m[0], m10 = m[1], m20 = m[2];
    const m01 = m[3], m11 = m[4], m21 = m[5];
    const m02 = m[6], m12 = m[7], m22 = m[8];
    const trace = m00 + m11 + m22;

    if (trace > 0) {
      const s = 2 * Math.sqrt(trace + 1);
      const invS = 1 / s;
      out[0] = (m21 - m12) * invS;
      out[1] = (m02 - m20) * invS;
      out[2] = (m10 - m01) * invS;
      out[3] = 0.25 * s;
    } else if (m00 >= m11 && m00 >= m22) {
      const s = 2 * Math.sqrt(Math.max(1e-12, 1 + m00 - m11 - m22));
      const invS = 1 / s;
      out[0] = 0.25 * s;
      out[1] = (m01 + m10) * invS;
      out[2] = (m02 + m20) * invS;
      out[3] = (m21 - m12) * invS;
    } else if (m11 >= m22) {
      const s = 2 * Math.sqrt(Math.max(1e-12, 1 + m11 - m00 - m22));
      const invS = 1 / s;
      out[0] = (m01 + m10) * invS;
      out[1] = 0.25 * s;
      out[2] = (m12 + m21) * invS;
      out[3] = (m02 - m20) * invS;
    } else {
      const s = 2 * Math.sqrt(Math.max(1e-12, 1 + m22 - m00 - m11));
      const invS = 1 / s;
      out[0] = (m02 + m20) * invS;
      out[1] = (m12 + m21) * invS;
      out[2] = 0.25 * s;
      out[3] = (m10 - m01) * invS;
    }
    return Quat.normalize(out, out);
  },

  /** Shortest-arc normalized linear interpolation. */
  nlerp(out: Quat, a: Quat, b: Quat, t: number): Quat {
    const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    const sign = dot < 0 ? -1 : 1;
    out[0] = a[0] + (b[0] * sign - a[0]) * t;
    out[1] = a[1] + (b[1] * sign - a[1]) * t;
    out[2] = a[2] + (b[2] * sign - a[2]) * t;
    out[3] = a[3] + (b[3] * sign - a[3]) * t;
    return Quat.normalize(out, out);
  },

  /** Shortest-arc spherical linear interpolation with nlerp fallback when cos(theta) -> 1. */
  slerp(out: Quat, a: Quat, b: Quat, t: number): Quat {
    let bx = b[0], by = b[1], bz = b[2], bw = b[3];
    let cosHalf = a[0] * bx + a[1] * by + a[2] * bz + a[3] * bw;
    if (cosHalf < 0) {
      cosHalf = -cosHalf;
      bx = -bx;
      by = -by;
      bz = -bz;
      bw = -bw;
    }
    if (cosHalf > 0.9995) {
      out[0] = a[0] + (bx - a[0]) * t;
      out[1] = a[1] + (by - a[1]) * t;
      out[2] = a[2] + (bz - a[2]) * t;
      out[3] = a[3] + (bw - a[3]) * t;
      return Quat.normalize(out, out);
    }
    const halfTheta = Math.acos(Math.min(1, cosHalf));
    const invSin = 1 / Math.sin(halfTheta);
    const w0 = Math.sin((1 - t) * halfTheta) * invSin;
    const w1 = Math.sin(t * halfTheta) * invSin;
    out[0] = a[0] * w0 + bx * w1;
    out[1] = a[1] * w0 + by * w1;
    out[2] = a[2] * w0 + bz * w1;
    out[3] = a[3] * w0 + bw * w1;
    return out;
  },

  /** Geodesic rotation angle between two unit quaternions in radians `[0, pi]`. */
  angularDistance(a: Quat, b: Quat): number {
    const ax = a[0], ay = a[1], az = a[2], aw = a[3];
    const bx = b[0], by = b[1], bz = b[2], bw = b[3];
    // Relative quaternion e = conj(a) * b avoids acos(1 - eps) sqrt precision loss
    const ex = aw * bx - ax * bw - ay * bz + az * by;
    const ey = aw * by + ax * bz - ay * bw - az * bx;
    const ez = aw * bz - ax * by + ay * bx - az * bw;
    const ew = Math.abs(aw * bw + ax * bx + ay * by + az * bz);
    return 2 * Math.atan2(Math.sqrt(ex * ex + ey * ey + ez * ez), ew);
  },
} as const;
