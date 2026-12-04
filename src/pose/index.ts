import { Mat3, Mat4, Quat, Vec3 } from '../math/index.js';

export interface PoseStabilizerOptions {
  processNoisePos?: number;
  processNoiseVel?: number;
  processNoiseRot?: number;
  measurementNoisePos?: number;
  measurementNoiseRot?: number;
  velocityDamping?: number;
  resetJumpDistance?: number;
}

export interface ImuFrame {
  gyro?: Vec3;
  accel?: Vec3;
  accelIsBodyFrame?: boolean;
}

interface PoseCtx {
  readonly p: Vec3;
  readonly v: Vec3;
  readonly q: Quat;
  readonly m: Mat3[]; // 0:Ppp 1:Ppv 2:Pvv 3:Pth 4:Sp 5:invS 6:Kp 7:Kv 8:A 9:B 10:Ft 11:G
  readonly v3: Vec3[]; // 0:sVa 1:sVb 2:sOm
  readonly q4: Quat[]; // 0:sQd 1:sQe 2:sQc
  readonly cfg: Float64Array; // [qPos, qVel, qRot, rPos, rRot, damp, jumpSq, ready, rP, rR, dt, tmp, 0.25, 1]
}

/**
 * Compact 9-state SE(3) Error-State Extended Kalman Filter (`pos[3]`, `vel[3]`, `quat[4]`)
 * on `SO(3) x R^3` with Lie manifold `exp`/`log` injection and zero hot-path heap allocations.
 */
export class PoseStabilizer {
  readonly position: Vec3 = Vec3.create();
  readonly velocity: Vec3 = Vec3.create();
  readonly orientation: Quat = Quat.create();
  private readonly x: PoseCtx;

  constructor(options: PoseStabilizerOptions = {}) {
    const rPos = options.measurementNoisePos ?? 0.015;
    const rRot = options.measurementNoiseRot ?? 0.03;
    const jump = options.resetJumpDistance ?? 0.75;
    const m: Mat3[] = [];
    for (let i = 0; i < 12; i++) m.push(Mat3.create());
    const v3: Vec3[] = [Vec3.create(), Vec3.create(), Vec3.create()];
    const q4: Quat[] = [Quat.create(), Quat.create(), Quat.create()];

    this.x = {
      p: this.position,
      v: this.velocity,
      q: this.orientation,
      m,
      v3,
      q4,
      cfg: new Float64Array([
        options.processNoisePos ?? 1e-4,
        options.processNoiseVel ?? 0.04,
        options.processNoiseRot ?? 2e-3,
        rPos * rPos,
        rRot * rRot,
        options.velocityDamping ?? 3.0,
        jump * jump,
        0,
        rPos * rPos,
        rRot * rRot,
        1 / 60,
        0,
        0.25,
        1,
      ]),
    };
    this.reset();
  }

  reset(): void {
    const x = this.x;
    Vec3.zero(x.p); Vec3.zero(x.v); Quat.identity(x.q);
    Mat3.identity(x.m[0]); Mat3.zero(x.m[1]); Mat3.identity(x.m[2]); Mat3.identity(x.m[3]);
    x.cfg[7] = 0;
  }

  predict(dtSec: number, imu?: ImuFrame): void {
    this.x.cfg[10] = dtSec;
    predictImpl(this.x, imu);
  }

  update(measPos: Vec3, measQuat: Quat, posSigma?: number, rotSigma?: number): void {
    const c = this.x.cfg;
    c[8] = posSigma !== undefined ? posSigma * posSigma : c[3];
    c[9] = rotSigma !== undefined ? rotSigma * rotSigma : c[4];
    updateImpl(this.x, measPos, measQuat);
  }

  step(measPos: Vec3, measQuat: Quat, dtSec: number, imu?: ImuFrame, posSigma?: number, rotSigma?: number): void {
    this.x.cfg[10] = dtSec;
    predictImpl(this.x, imu);
    this.update(measPos, measQuat, posSigma, rotSigma);
  }

  writeMatrix(outMat4: Mat4): Mat4 {
    return Mat4.fromRotationTranslation(outMat4, this.orientation, this.position);
  }

  applyToObject3D(target: {
    position: { set(x: number, y: number, z: number): unknown };
    quaternion: { set(x: number, y: number, z: number, w: number): unknown };
  }): void {
    target.position.set(this.position[0], this.position[1], this.position[2]);
    target.quaternion.set(this.orientation[0], this.orientation[1], this.orientation[2], this.orientation[3]);
  }
}

function predictImpl(s: PoseCtx, imu?: ImuFrame): void {
  const c = s.cfg;
  if (c[7] === 0) return;
  const rawDt = c[10], dt = rawDt < 1e-4 ? 1e-4 : rawDt > 0.25 ? 0.25 : rawDt;
  const m = s.m, v3 = s.v3, q4 = s.q4;
  const Ppp = m[0], Ppv = m[1], Pvv = m[2], Pth = m[3];

  if (imu?.gyro) {
    for (let k = 0; k < 3; k++) v3[2][k] = imu.gyro[k] * dt;
    Quat.normalize(s.q, Quat.mul(s.q, s.q, Quat.exp(q4[0], v3[2])));
    Mat3.expSO3(m[10], Vec3.negate(v3[0], v3[2]));
    Mat3.mulTransposeRight(Pth, Mat3.mul(m[8], m[10], Pth), m[10]);
  }
  c[11] = c[2] * dt;
  addDiag(Pth, c, 11);

  const hasAcc = imu?.accel !== undefined;
  const gamma = Math.exp((hasAcc ? -0.25 : -1) * c[5] * dt);
  for (let k = 0; k < 3; k++) { s.p[k] += s.v[k] * dt; s.v[k] *= gamma; }
  if (hasAcc) {
    if (imu!.accelIsBodyFrame !== false) Quat.rotateVec3(v3[0], s.q, imu!.accel!);
    else Vec3.copy(v3[0], imu!.accel!);
    const dtH = 0.5 * dt * dt;
    for (let k = 0; k < 3; k++) { s.p[k] += v3[0][k] * dtH; s.v[k] += v3[0][k] * dt; }
  }

  const dt2 = dt * dt, g2 = gamma * gamma;
  for (let col = 0; col < 3; col++) {
    for (let row = 0; row < 3; row++) {
      const idx = col * 3 + row;
      Ppp[idx] += dt * (Ppv[idx] + Ppv[row * 3 + col]) + dt2 * Pvv[idx];
    }
  }
  for (let i = 0; i < 9; i++) {
    Ppv[i] = gamma * (Ppv[i] + dt * Pvv[i]);
    Pvv[i] *= g2;
  }
  c[11] = c[0] * dt; addDiag(Ppp, c, 11);
  c[11] = c[1] * dt; addDiag(Pvv, c, 11);
}

function updateImpl(s: PoseCtx, zPos: Vec3, zQuat: Quat): void {
  const c = s.cfg, m = s.m, v3 = s.v3, q4 = s.q4;
  const Ppp = m[0], Ppv = m[1], Pvv = m[2], Pth = m[3];

  const dx = s.p[0] - zPos[0], dy = s.p[1] - zPos[1], dz = s.p[2] - zPos[2];
  if (c[7] === 0 || dx * dx + dy * dy + dz * dz > c[6]) {
    Vec3.copy(s.p, zPos); Vec3.zero(s.v); Quat.normalize(s.q, zQuat);
    addDiag(Mat3.zero(Ppp), c, 8);
    Mat3.zero(Ppv);
    addDiag(Mat3.zero(Pvv), c, 12);
    addDiag(Mat3.zero(Pth), c, 9);
    c[7] = 1;
    return;
  }

  const Sp = m[4], invS = m[5], Kp = m[6], Kv = m[7], A = m[8], B = m[9];
  Vec3.sub(v3[0], zPos, s.p);
  if (Mat3.invert(invS, addDiag(Mat3.copy(Sp, Ppp), c, 8))) {
    Mat3.mul(Kp, Ppp, invS);
    Mat3.mulTransposeLeft(Kv, Ppv, invS);
    Vec3.add(s.p, s.p, Mat3.mulVec(v3[1], Kp, v3[0]));
    Vec3.add(s.v, s.v, Mat3.mulVec(v3[1], Kv, v3[0]));
    Mat3.sub(Pvv, Pvv, Mat3.mul(A, Kv, Ppv)); sym3(Pvv);
    Mat3.sub(Ppv, Ppv, Mat3.mul(A, Kp, Ppv));
    Mat3.sub(Ppp, Ppp, Mat3.mul(A, Kp, Ppp)); sym3(Ppp);
  }

  Quat.log(v3[0], Quat.mul(q4[1], Quat.conjugate(q4[2], s.q), zQuat));
  if (Mat3.invert(invS, addDiag(Mat3.copy(Sp, Pth), c, 9))) {
    Mat3.mul(Kp, Pth, invS);
    Mat3.mulVec(v3[2], Kp, v3[0]);
    Quat.normalize(s.q, Quat.mul(s.q, s.q, Quat.exp(q4[0], v3[2])));
    Mat3.sub(B, Pth, Mat3.mul(A, Kp, Pth));
    const G = Mat3.skew(m[11], v3[2]);
    for (let i = 0; i < 9; i++) G[i] *= -0.5;
    addDiag(G, c, 13);
    Mat3.mulTransposeRight(Pth, Mat3.mul(A, G, B), G);
    sym3(Pth);
  }
}

function addDiag(m: Mat3, c: Float64Array, i: number): Mat3 {
  const v = c[i];
  m[0] += v; m[4] += v; m[8] += v;
  return m;
}

function sym3(m: Mat3): void {
  m[1] = m[3] = 0.5 * (m[1] + m[3]);
  m[2] = m[6] = 0.5 * (m[2] + m[6]);
  m[5] = m[7] = 0.5 * (m[5] + m[7]);
}
