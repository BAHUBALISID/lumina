import { Mat3 } from './mat3.js';
import { Quat } from './quat.js';
import { Vec3 } from './vec3.js';

const M4_A = new Float64Array(16);
const M4_B = new Float64Array(16);
const M4_R3 = new Float32Array(9);
const M4_X = Vec3.create();
const M4_Y = Vec3.create();
const M4_Z = Vec3.create();

/**
 * Column-major 4x4 matrix stored as a `Float32Array(16)`.
 * Compatible directly with WebGL / WebXR (`XRRigidTransform.matrix`) / Three.js (`Matrix4.elements`).
 */
export type Mat4 = Float32Array;

export const Mat4 = {
  /** Allocate a new 4x4 identity matrix (initialization only). */
  create(): Mat4 {
    const out = new Float32Array(16);
    out[0] = out[5] = out[10] = out[15] = 1;
    return out;
  },

  identity(out: Mat4): Mat4 {
    out.fill(0, 0, 16);
    out[0] = out[5] = out[10] = out[15] = 1;
    return out;
  },

  copy(out: Mat4, a: Mat4): Mat4 {
    for (let i = 0; i < 16; i++) out[i] = a[i];
    return out;
  },

  /** Alias-safe column-major product `out = a * b`. */
  mul(out: Mat4, a: Mat4, b: Mat4): Mat4 {
    for (let c = 0; c < 16; c += 4) {
      const b0 = b[c], b1 = b[c + 1], b2 = b[c + 2], b3 = b[c + 3];
      for (let r = 0; r < 4; r++) {
        M4_A[c + r] = a[r] * b0 + a[r + 4] * b1 + a[r + 8] * b2 + a[r + 12] * b3;
      }
    }
    for (let i = 0; i < 16; i++) out[i] = M4_A[i];
    return out;
  },

  transpose(out: Mat4, a: Mat4): Mat4 {
    for (let i = 0; i < 16; i++) M4_A[i] = a[i];
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) out[c * 4 + r] = M4_A[r * 4 + c];
    }
    return out;
  },

  /** Build rigid `SE(3)` matrix from unit quaternion `q` and translation `t`. */
  fromRotationTranslation(out: Mat4, q: Quat, t: Vec3): Mat4 {
    return Mat4.fromMat3Translation(out, Mat3.fromQuat(M4_R3, q), t);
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
    Quat.fromMat3(outQuat, m, 4);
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
    for (let i = 0; i < 16; i++) {
      M4_A[i] = m[i];
      M4_B[i] = i % 5 === 0 ? 1 : 0;
    }
    for (let i = 0; i < 4; i++) {
      let piv = i, maxV = Math.abs(M4_A[i * 5]);
      for (let r = i + 1; r < 4; r++) {
        const v = Math.abs(M4_A[i * 4 + r]);
        if (v > maxV) { maxV = v; piv = r; }
      }
      if (maxV <= 1e-12) return false;
      const inv = 1 / M4_A[i * 4 + piv];
      for (let c = 0; c < 16; c += 4) {
        if (piv !== i) {
          let t = M4_A[c + i]; M4_A[c + i] = M4_A[c + piv]; M4_A[c + piv] = t;
          t = M4_B[c + i]; M4_B[c + i] = M4_B[c + piv]; M4_B[c + piv] = t;
        }
        M4_A[c + i] *= inv;
        M4_B[c + i] *= inv;
      }
      for (let r = 0; r < 4; r++) {
        if (r === i) continue;
        const f = M4_A[i * 4 + r];
        if (f !== 0) {
          for (let c = 0; c < 16; c += 4) {
            M4_A[c + r] -= f * M4_A[c + i];
            M4_B[c + r] -= f * M4_B[c + i];
          }
        }
      }
    }
    for (let i = 0; i < 16; i++) out[i] = M4_B[i];
    return true;
  },

  /** Right-handed perspective projection matrix compatible with WebGL / Three.js NDC `[-1, 1]`. */
  perspective(out: Mat4, fovYRad: number, aspect: number, near: number, far: number): Mat4 {
    const f = 1 / Math.tan(fovYRad * 0.5), nf = Number.isFinite(far) ? 1 / (near - far) : 0;
    out.fill(0, 0, 16);
    out[0] = f / aspect; out[5] = f; out[11] = -1;
    out[10] = nf ? (far + near) * nf : -1;
    out[14] = nf ? 2 * far * near * nf : -2 * near;
    return out;
  },

  /** Right-handed camera view matrix looking from `eye` toward `target` with `up`. */
  lookAt(out: Mat4, eye: Vec3, target: Vec3, up: Vec3): Mat4 {
    Vec3.sub(M4_Z, eye, target);
    if (Vec3.lengthSq(M4_Z) <= 1e-24) return Mat4.identity(out);
    Vec3.normalize(M4_Z, M4_Z);
    Vec3.cross(M4_X, up, M4_Z);
    if (Vec3.lengthSq(M4_X) <= 1e-24) {
      const fx = Math.abs(M4_Z[0]) < 0.9 ? 1 : 0;
      Vec3.set(M4_Y, fx, fx ^ 1, 0);
      Vec3.cross(M4_X, M4_Y, M4_Z);
    }
    Vec3.normalize(M4_X, M4_X);
    Vec3.cross(M4_Y, M4_Z, M4_X);

    out[0] = M4_X[0]; out[1] = M4_Y[0]; out[2] = M4_Z[0]; out[3] = 0;
    out[4] = M4_X[1]; out[5] = M4_Y[1]; out[6] = M4_Z[1]; out[7] = 0;
    out[8] = M4_X[2]; out[9] = M4_Y[2]; out[10] = M4_Z[2]; out[11] = 0;
    out[12] = -Vec3.dot(M4_X, eye);
    out[13] = -Vec3.dot(M4_Y, eye);
    out[14] = -Vec3.dot(M4_Z, eye);
    out[15] = 1;
    return out;
  },
} as const;
