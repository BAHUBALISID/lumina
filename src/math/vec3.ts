/** Zero-allocation 3D vector stored as a Float32Array `[x, y, z]`. */
export type Vec3 = Float32Array;

export const Vec3 = {
  /** Allocate a new 3-float vector (initialization only; avoid inside render loops). */
  create(x = 0, y = 0, z = 0): Vec3 {
    const out = new Float32Array(3);
    out[0] = x;
    out[1] = y;
    out[2] = z;
    return out;
  },

  set(out: Vec3, x: number, y: number, z: number): Vec3 {
    out[0] = x;
    out[1] = y;
    out[2] = z;
    return out;
  },

  zero(out: Vec3): Vec3 {
    out[0] = 0;
    out[1] = 0;
    out[2] = 0;
    return out;
  },

  copy(out: Vec3, a: Vec3): Vec3 {
    out[0] = a[0];
    out[1] = a[1];
    out[2] = a[2];
    return out;
  },

  add(out: Vec3, a: Vec3, b: Vec3): Vec3 {
    out[0] = a[0] + b[0];
    out[1] = a[1] + b[1];
    out[2] = a[2] + b[2];
    return out;
  },

  sub(out: Vec3, a: Vec3, b: Vec3): Vec3 {
    out[0] = a[0] - b[0];
    out[1] = a[1] - b[1];
    out[2] = a[2] - b[2];
    return out;
  },

  scale(out: Vec3, a: Vec3, s: number): Vec3 {
    out[0] = a[0] * s;
    out[1] = a[1] * s;
    out[2] = a[2] * s;
    return out;
  },

  addScaled(out: Vec3, a: Vec3, b: Vec3, s: number): Vec3 {
    out[0] = a[0] + b[0] * s;
    out[1] = a[1] + b[1] * s;
    out[2] = a[2] + b[2] * s;
    return out;
  },

  negate(out: Vec3, a: Vec3): Vec3 {
    out[0] = -a[0];
    out[1] = -a[1];
    out[2] = -a[2];
    return out;
  },

  dot(a: Vec3, b: Vec3): number {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  },

  cross(out: Vec3, a: Vec3, b: Vec3): Vec3 {
    const ax = a[0];
    const ay = a[1];
    const az = a[2];
    const bx = b[0];
    const by = b[1];
    const bz = b[2];
    out[0] = ay * bz - az * by;
    out[1] = az * bx - ax * bz;
    out[2] = ax * by - ay * bx;
    return out;
  },

  lengthSq(a: Vec3): number {
    const x = a[0];
    const y = a[1];
    const z = a[2];
    return x * x + y * y + z * z;
  },

  length(a: Vec3): number {
    const x = a[0];
    const y = a[1];
    const z = a[2];
    return Math.sqrt(x * x + y * y + z * z);
  },

  distanceSq(a: Vec3, b: Vec3): number {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
  },

  distance(a: Vec3, b: Vec3): number {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return Math.sqrt(dx * dx + dy * dy + dz * dz);
  },

  /** Normalize `a` into `out`; writes zero vector if norm is near zero. */
  normalize(out: Vec3, a: Vec3): Vec3 {
    const x = a[0];
    const y = a[1];
    const z = a[2];
    const lenSq = x * x + y * y + z * z;
    if (lenSq <= 1e-24) {
      out[0] = 0;
      out[1] = 0;
      out[2] = 0;
      return out;
    }
    const inv = 1 / Math.sqrt(lenSq);
    out[0] = x * inv;
    out[1] = y * inv;
    out[2] = z * inv;
    return out;
  },

  lerp(out: Vec3, a: Vec3, b: Vec3, t: number): Vec3 {
    const ax = a[0];
    const ay = a[1];
    const az = a[2];
    out[0] = ax + (b[0] - ax) * t;
    out[1] = ay + (b[1] - ay) * t;
    out[2] = az + (b[2] - az) * t;
    return out;
  },

  min(out: Vec3, a: Vec3, b: Vec3): Vec3 {
    out[0] = a[0] < b[0] ? a[0] : b[0];
    out[1] = a[1] < b[1] ? a[1] : b[1];
    out[2] = a[2] < b[2] ? a[2] : b[2];
    return out;
  },

  max(out: Vec3, a: Vec3, b: Vec3): Vec3 {
    out[0] = a[0] > b[0] ? a[0] : b[0];
    out[1] = a[1] > b[1] ? a[1] : b[1];
    out[2] = a[2] > b[2] ? a[2] : b[2];
    return out;
  },

  /** Multiply column-major 3x3 matrix `m` by vector `v` (`out = m * v`). */
  transformMat3(out: Vec3, v: Vec3, m: Float32Array): Vec3 {
    const x = v[0];
    const y = v[1];
    const z = v[2];
    out[0] = m[0] * x + m[3] * y + m[6] * z;
    out[1] = m[1] * x + m[4] * y + m[7] * z;
    out[2] = m[2] * x + m[5] * y + m[8] * z;
    return out;
  },

  /** Transform 3D point by column-major 4x4 matrix `m` with perspective divide. */
  transformMat4(out: Vec3, v: Vec3, m: Float32Array): Vec3 {
    const x = v[0];
    const y = v[1];
    const z = v[2];
    const w = m[3] * x + m[7] * y + m[11] * z + m[15];
    const invW = Math.abs(w) > 1e-12 ? 1 / w : 1;
    out[0] = (m[0] * x + m[4] * y + m[8] * z + m[12]) * invW;
    out[1] = (m[1] * x + m[5] * y + m[9] * z + m[13]) * invW;
    out[2] = (m[2] * x + m[6] * y + m[10] * z + m[14]) * invW;
    return out;
  },

  /** Transform 3D direction vector by the upper-3x3 of column-major `Mat4` `m`. */
  transformMat4Dir(out: Vec3, v: Vec3, m: Float32Array): Vec3 {
    const x = v[0];
    const y = v[1];
    const z = v[2];
    out[0] = m[0] * x + m[4] * y + m[8] * z;
    out[1] = m[1] * x + m[5] * y + m[9] * z;
    out[2] = m[2] * x + m[6] * y + m[10] * z;
    return out;
  },

  /** Read 3D point `index` from a packed `[x,y,z,...]` `Float32Array` without allocating a subarray. */
  readAt(out: Vec3, packed: Float32Array, index: number): Vec3 {
    const o = index * 3;
    out[0] = packed[o];
    out[1] = packed[o + 1];
    out[2] = packed[o + 2];
    return out;
  },

  /** Write `v` at point slot `index` into a packed `[x,y,z,...]` `Float32Array`. */
  writeAt(packed: Float32Array, index: number, v: Vec3): void {
    const o = index * 3;
    packed[o] = v[0];
    packed[o + 1] = v[1];
    packed[o + 2] = v[2];
  },
} as const;
