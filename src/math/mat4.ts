import { Mat3 } from './mat3.js';
import { Quat } from './quat.js';
import { Vec3 } from './vec3.js';

/**
 * Column-major 4x4 matrix stored as a `Float32Array(16)`.
 * Compatible directly with WebGL / WebXR (`XRRigidTransform.matrix`) / Three.js (`Matrix4.elements`).
 */
export type Mat4 = Float32Array;

export const Mat4 = {
  /** Allocate a new 4x4 identity matrix (initialization only). */
  create(): Mat4 {
    const out = new Float32Array(16);
    out[0] = 1;
    out[5] = 1;
    out[10] = 1;
    out[15] = 1;
    return out;
  },

  identity(out: Mat4): Mat4 {
    out[0] = 1; out[1] = 0; out[2] = 0; out[3] = 0;
    out[4] = 0; out[5] = 1; out[6] = 0; out[7] = 0;
    out[8] = 0; out[9] = 0; out[10] = 1; out[11] = 0;
    out[12] = 0; out[13] = 0; out[14] = 0; out[15] = 1;
    return out;
  },

  copy(out: Mat4, a: Mat4): Mat4 {
    for (let i = 0; i < 16; i++) out[i] = a[i];
    return out;
  },

  /** Alias-safe column-major product `out = a * b`. */
  mul(out: Mat4, a: Mat4, b: Mat4): Mat4 {
    const a00 = a[0], a10 = a[1], a20 = a[2], a30 = a[3];
    const a01 = a[4], a11 = a[5], a21 = a[6], a31 = a[7];
    const a02 = a[8], a12 = a[9], a22 = a[10], a32 = a[11];
    const a03 = a[12], a13 = a[13], a23 = a[14], a33 = a[15];

    let b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
    out[0] = a00 * b0 + a01 * b1 + a02 * b2 + a03 * b3;
    out[1] = a10 * b0 + a11 * b1 + a12 * b2 + a13 * b3;
    out[2] = a20 * b0 + a21 * b1 + a22 * b2 + a23 * b3;
    out[3] = a30 * b0 + a31 * b1 + a32 * b2 + a33 * b3;

    b0 = b[4]; b1 = b[5]; b2 = b[6]; b3 = b[7];
    out[4] = a00 * b0 + a01 * b1 + a02 * b2 + a03 * b3;
    out[5] = a10 * b0 + a11 * b1 + a12 * b2 + a13 * b3;
    out[6] = a20 * b0 + a21 * b1 + a22 * b2 + a23 * b3;
    out[7] = a30 * b0 + a31 * b1 + a32 * b2 + a33 * b3;

    b0 = b[8]; b1 = b[9]; b2 = b[10]; b3 = b[11];
    out[8] = a00 * b0 + a01 * b1 + a02 * b2 + a03 * b3;
    out[9] = a10 * b0 + a11 * b1 + a12 * b2 + a13 * b3;
    out[10] = a20 * b0 + a21 * b1 + a22 * b2 + a23 * b3;
    out[11] = a30 * b0 + a31 * b1 + a32 * b2 + a33 * b3;

    b0 = b[12]; b1 = b[13]; b2 = b[14]; b3 = b[15];
    out[12] = a00 * b0 + a01 * b1 + a02 * b2 + a03 * b3;
    out[13] = a10 * b0 + a11 * b1 + a12 * b2 + a13 * b3;
    out[14] = a20 * b0 + a21 * b1 + a22 * b2 + a23 * b3;
    out[15] = a30 * b0 + a31 * b1 + a32 * b2 + a33 * b3;
    return out;
  },

  transpose(out: Mat4, a: Mat4): Mat4 {
    if (out === a) {
      const a01 = a[4], a02 = a[8], a03 = a[12];
      const a12 = a[9], a13 = a[13], a23 = a[14];
      out[4] = a[1]; out[8] = a[2]; out[12] = a[3];
      out[9] = a[6]; out[13] = a[7]; out[14] = a[11];
      out[1] = a01; out[2] = a02; out[3] = a03;
      out[6] = a12; out[7] = a13; out[11] = a23;
      return out;
    }
    out[0] = a[0]; out[1] = a[4]; out[2] = a[8]; out[3] = a[12];
    out[4] = a[1]; out[5] = a[5]; out[6] = a[9]; out[7] = a[13];
    out[8] = a[2]; out[9] = a[6]; out[10] = a[10]; out[11] = a[14];
    out[12] = a[3]; out[13] = a[7]; out[14] = a[11]; out[15] = a[15];
    return out;
  },

  /** Build rigid `SE(3)` matrix from unit quaternion `q` and translation `t`. */
  fromRotationTranslation(out: Mat4, q: Quat, t: Vec3): Mat4 {
    const x = q[0], y = q[1], z = q[2], w = q[3];
    const x2 = x + x, y2 = y + y, z2 = z + z;
    const xx = x * x2, xy = x * y2, xz = x * z2;
    const yy = y * y2, yz = y * z2, zz = z * z2;
    const wx = w * x2, wy = w * y2, wz = w * z2;

    out[0] = 1 - (yy + zz);
    out[1] = xy + wz;
    out[2] = xz - wy;
    out[3] = 0;

    out[4] = xy - wz;
    out[5] = 1 - (xx + zz);
    out[6] = yz + wx;
    out[7] = 0;

    out[8] = xz + wy;
    out[9] = yz - wx;
    out[10] = 1 - (xx + yy);
    out[11] = 0;

    out[12] = t[0];
    out[13] = t[1];
    out[14] = t[2];
    out[15] = 1;
    return out;
  },

  /** Build rigid `SE(3)` matrix from `Mat3` rotation `r` and translation `t`. */
  fromMat3Translation(out: Mat4, r: Mat3, t: Vec3): Mat4 {
    out[0] = r[0]; out[1] = r[1]; out[2] = r[2]; out[3] = 0;
    out[4] = r[3]; out[5] = r[4]; out[6] = r[5]; out[7] = 0;
    out[8] = r[6]; out[9] = r[7]; out[10] = r[8]; out[11] = 0;
    out[12] = t[0]; out[13] = t[1]; out[14] = t[2]; out[15] = 1;
    return out;
  },

  /** Extract upper-3x3 matrix into `out`. */
  toMat3(out: Mat3, m: Mat4): Mat3 {
    out[0] = m[0]; out[1] = m[1]; out[2] = m[2];
    out[3] = m[4]; out[4] = m[5]; out[5] = m[6];
    out[6] = m[8]; out[7] = m[9]; out[8] = m[10];
    return out;
  },

  /** Extract translation and quaternion from a rigid `Mat4` (zero allocations). */
  toQuatTranslation(outQuat: Quat, outPos: Vec3, m: Mat4): void {
    const m00 = m[0], m10 = m[1], m20 = m[2];
    const m01 = m[4], m11 = m[5], m21 = m[6];
    const m02 = m[8], m12 = m[9], m22 = m[10];
    const trace = m00 + m11 + m22;

    if (trace > 0) {
      const s = 2 * Math.sqrt(trace + 1);
      const invS = 1 / s;
      outQuat[0] = (m21 - m12) * invS;
      outQuat[1] = (m02 - m20) * invS;
      outQuat[2] = (m10 - m01) * invS;
      outQuat[3] = 0.25 * s;
    } else if (m00 >= m11 && m00 >= m22) {
      const s = 2 * Math.sqrt(Math.max(1e-12, 1 + m00 - m11 - m22));
      const invS = 1 / s;
      outQuat[0] = 0.25 * s;
      outQuat[1] = (m01 + m10) * invS;
      outQuat[2] = (m02 + m20) * invS;
      outQuat[3] = (m21 - m12) * invS;
    } else if (m11 >= m22) {
      const s = 2 * Math.sqrt(Math.max(1e-12, 1 + m11 - m00 - m22));
      const invS = 1 / s;
      outQuat[0] = (m01 + m10) * invS;
      outQuat[1] = 0.25 * s;
      outQuat[2] = (m12 + m21) * invS;
      outQuat[3] = (m02 - m20) * invS;
    } else {
      const s = 2 * Math.sqrt(Math.max(1e-12, 1 + m22 - m00 - m11));
      const invS = 1 / s;
      outQuat[0] = (m02 + m20) * invS;
      outQuat[1] = (m12 + m21) * invS;
      outQuat[2] = 0.25 * s;
      outQuat[3] = (m10 - m01) * invS;
    }
    Quat.normalize(outQuat, outQuat);

    outPos[0] = m[12];
    outPos[1] = m[13];
    outPos[2] = m[14];
  },

  /**
   * Fast O(1) rigid transform inverse (`[R^T | -R^T * t]`) assuming orthonormal upper-3x3.
   * Alias-safe.
   */
  invertRigid(out: Mat4, m: Mat4): Mat4 {
    const r00 = m[0], r10 = m[1], r20 = m[2];
    const r01 = m[4], r11 = m[5], r21 = m[6];
    const r02 = m[8], r12 = m[9], r22 = m[10];
    const tx = m[12], ty = m[13], tz = m[14];

    out[0] = r00; out[1] = r01; out[2] = r02; out[3] = 0;
    out[4] = r10; out[5] = r11; out[6] = r12; out[7] = 0;
    out[8] = r20; out[9] = r21; out[10] = r22; out[11] = 0;

    out[12] = -(r00 * tx + r10 * ty + r20 * tz);
    out[13] = -(r01 * tx + r11 * ty + r21 * tz);
    out[14] = -(r02 * tx + r12 * ty + r22 * tz);
    out[15] = 1;
    return out;
  },

  /** General 4x4 alias-safe inverse. Returns `false` (leaving `out` untouched) when singular. */
  invert(out: Mat4, m: Mat4): boolean {
    const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
    const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
    const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
    const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];

    const b00 = a00 * a11 - a01 * a10;
    const b01 = a00 * a12 - a02 * a10;
    const b02 = a00 * a13 - a03 * a10;
    const b03 = a01 * a12 - a02 * a11;
    const b04 = a01 * a13 - a03 * a11;
    const b05 = a02 * a13 - a03 * a12;
    const b06 = a20 * a31 - a21 * a30;
    const b07 = a20 * a32 - a22 * a30;
    const b08 = a20 * a33 - a23 * a30;
    const b09 = a21 * a32 - a22 * a31;
    const b10 = a21 * a33 - a23 * a31;
    const b11 = a22 * a33 - a23 * a32;

    const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (Math.abs(det) <= 1e-12) return false;
    const invDet = 1 / det;

    out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * invDet;
    out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * invDet;
    out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * invDet;
    out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * invDet;

    out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * invDet;
    out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * invDet;
    out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * invDet;
    out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * invDet;

    out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * invDet;
    out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * invDet;
    out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * invDet;
    out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * invDet;

    out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * invDet;
    out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * invDet;
    out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * invDet;
    out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * invDet;
    return true;
  },

  /** Right-handed perspective projection matrix compatible with WebGL / Three.js NDC `[-1, 1]`. */
  perspective(out: Mat4, fovYRad: number, aspect: number, near: number, far: number): Mat4 {
    const f = 1 / Math.tan(fovYRad * 0.5);
    out[0] = f / aspect;
    out[1] = 0; out[2] = 0; out[3] = 0;
    out[4] = 0; out[5] = f; out[6] = 0; out[7] = 0;
    out[8] = 0; out[9] = 0; out[11] = -1;
    out[12] = 0; out[13] = 0; out[15] = 0;

    if (Number.isFinite(far)) {
      const nf = 1 / (near - far);
      out[10] = (far + near) * nf;
      out[14] = 2 * far * near * nf;
    } else {
      out[10] = -1;
      out[14] = -2 * near;
    }
    return out;
  },

  /** Right-handed camera view matrix looking from `eye` toward `target` with `up`. */
  lookAt(out: Mat4, eye: Vec3, target: Vec3, up: Vec3): Mat4 {
    const ex = eye[0], ey = eye[1], ez = eye[2];
    let zx = ex - target[0];
    let zy = ey - target[1];
    let zz = ez - target[2];
    const zSq = zx * zx + zy * zy + zz * zz;
    if (zSq <= 1e-24) return Mat4.identity(out);
    const invZ = 1 / Math.sqrt(zSq);
    zx *= invZ; zy *= invZ; zz *= invZ;

    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    const xSq = xx * xx + xy * xy + xz * xz;
    if (xSq <= 1e-24) {
      // Collinear `up` and view direction fallback
      xx = Math.abs(zx) < 0.9 ? 1 : 0;
      xy = Math.abs(zx) < 0.9 ? 0 : 1;
      xz = 0;
      const cx = xy * zz - xz * zy;
      const cy = xz * zx - xx * zz;
      const cz = xx * zy - xy * zx;
      const invC = 1 / Math.sqrt(cx * cx + cy * cy + cz * cz);
      xx = cx * invC; xy = cy * invC; xz = cz * invC;
    } else {
      const invX = 1 / Math.sqrt(xSq);
      xx *= invX; xy *= invX; xz *= invX;
    }

    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;

    out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
    out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
    out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
    out[12] = -(xx * ex + xy * ey + xz * ez);
    out[13] = -(yx * ex + yy * ey + yz * ez);
    out[14] = -(zx * ex + zy * ey + zz * ez);
    out[15] = 1;
    return out;
  },
} as const;
