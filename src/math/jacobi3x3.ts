import { Mat3 } from './mat3.js';
import { Vec3 } from './vec3.js';

export interface Jacobi3x3Workspace {
  /** Eigenvalues sorted descending: `eigenvalues[0] >= eigenvalues[1] >= eigenvalues[2]`. */
  readonly eigenvalues: Vec3;
  /** Orthonormal right-handed eigenvector columns matching `eigenvalues` (`det = +1`). */
  readonly eigenvectors: Mat3;
  /** Number of Givens rotations executed on the latest `solve()` call. */
  iterations: number;
}

const J_A = new Float64Array(9); // symmetric 3x3 working registers
const J_V = new Float64Array(9); // double-precision eigenvector registers

/** Zero-allocation max-pivot Jacobi eigensolver for 3x3 real symmetric matrices. */
export const Jacobi3x3 = {
  createWorkspace(): Jacobi3x3Workspace {
    return { eigenvalues: Vec3.create(), eigenvectors: Mat3.create(), iterations: 0 };
  },

  solve(
    out: Jacobi3x3Workspace,
    symMat: Mat3,
    maxRotations = 24,
    relTolerance = 1e-7,
  ): Jacobi3x3Workspace {
    J_A[0] = symMat[0]; J_A[4] = symMat[4]; J_A[8] = symMat[8];
    J_A[1] = J_A[3] = 0.5 * (symMat[1] + symMat[3]);
    J_A[2] = J_A[6] = 0.5 * (symMat[2] + symMat[6]);
    J_A[5] = J_A[7] = 0.5 * (symMat[5] + symMat[7]);

    J_V.fill(0);
    J_V[0] = J_V[4] = J_V[8] = 1;

    const scale =
      Math.abs(J_A[0]) + Math.abs(J_A[4]) + Math.abs(J_A[8]) +
      Math.abs(J_A[1]) + Math.abs(J_A[2]) + Math.abs(J_A[5]);
    const thresh = (scale > 0 ? scale : 1) * relTolerance;

    let iter = 0;
    for (; iter < maxRotations; iter++) {
      const m01 = Math.abs(J_A[3]), m02 = Math.abs(J_A[6]), m12 = Math.abs(J_A[7]);
      let p = 1, q = 2, apq = J_A[7], maxOff = m12;
      if (m01 >= m02 && m01 >= m12) { p = 0; q = 1; apq = J_A[3]; maxOff = m01; }
      else if (m02 >= m12) { p = 0; q = 2; apq = J_A[6]; maxOff = m02; }
      if (maxOff <= thresh) break;

      const r = 3 - p - q;
      const pp = p * 4, qq = q * 4;
      const tau = (J_A[qq] - J_A[pp]) / (2 * apq);
      const t = (tau < 0 ? -1 : 1) / ((tau < 0 ? -tau : tau) + Math.sqrt(1 + tau * tau));
      const c = 1 / Math.sqrt(1 + t * t), s = t * c;

      J_A[pp] -= t * apq;
      J_A[qq] += t * apq;
      J_A[p * 3 + q] = J_A[q * 3 + p] = 0;

      const arp = J_A[p * 3 + r], arq = J_A[q * 3 + r];
      J_A[p * 3 + r] = J_A[r * 3 + p] = c * arp - s * arq;
      J_A[q * 3 + r] = J_A[r * 3 + q] = s * arp + c * arq;

      const po = p * 3, qo = q * 3;
      for (let k = 0; k < 3; k++) {
        const vp = J_V[po + k], vq = J_V[qo + k];
        J_V[po + k] = c * vp - s * vq;
        J_V[qo + k] = s * vp + c * vq;
      }
    }

    // Order column permutation descending [c0, c1, c2] with det(V) = +1
    let i0 = 0, i1 = 1, i2 = 2, flips = 0, tmp: number;
    if (J_A[i0 * 4] < J_A[i1 * 4]) { tmp = i0; i0 = i1; i1 = tmp; flips++; }
    if (J_A[i1 * 4] < J_A[i2 * 4]) { tmp = i1; i1 = i2; i2 = tmp; flips++; }
    if (J_A[i0 * 4] < J_A[i1 * 4]) { tmp = i0; i0 = i1; i1 = tmp; flips++; }

    out.eigenvalues[0] = J_A[i0 * 4];
    out.eigenvalues[1] = J_A[i1 * 4];
    out.eigenvalues[2] = J_A[i2 * 4];

    const ev = out.eigenvectors;
    const s2 = (flips & 1) === 1 ? -1 : 1;
    for (let k = 0; k < 3; k++) {
      ev[k] = J_V[i0 * 3 + k];
      ev[3 + k] = J_V[i1 * 3 + k];
      ev[6 + k] = J_V[i2 * 3 + k] * s2;
    }
    out.iterations = iter;
    return out;
  },

  extractEigenvector(out: Vec3, ws: Jacobi3x3Workspace, colIndex: 0 | 1 | 2 = 2): Vec3 {
    const base = colIndex * 3;
    const ev = ws.eigenvectors;
    out[0] = ev[base]; out[1] = ev[base + 1]; out[2] = ev[base + 2];
    return out;
  },
} as const;
