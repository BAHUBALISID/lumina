import { Mat3 } from './mat3.js';
import { Vec3 } from './vec3.js';

/** Pre-allocated output scratchpad for `Jacobi3x3.solve`. */
export interface Jacobi3x3Workspace {
  /** Eigenvalues sorted descending: `eigenvalues[0] >= eigenvalues[1] >= eigenvalues[2]`. */
  readonly eigenvalues: Vec3;
  /** Orthonormal right-handed eigenvector columns matching `eigenvalues` (`det = +1`). */
  readonly eigenvectors: Mat3;
  /** Number of Givens rotations executed on the latest `solve()` call. */
  iterations: number;
}

/**
 * Closed-loop zero-allocation cyclic/max-pivot Jacobi eigensolver for 3x3 real symmetric matrices
 * (covariance matrices in RANSAC plane fitting, inertia tensors, polar projections).
 */
export const Jacobi3x3 = {
  /** Allocate a reusable eigensolver workspace (initialization only). */
  createWorkspace(): Jacobi3x3Workspace {
    return {
      eigenvalues: Vec3.create(),
      eigenvectors: Mat3.create(),
      iterations: 0,
    };
  },

  /**
   * Diagonalize a 3x3 symmetric `Mat3` in double-precision scalar registers with zero heap allocations.
   * Eigenvalues are sorted descending (`λ0 >= λ1 >= λ2`) and eigenvector column 2 corresponds
   * to the smallest eigenvalue (exact least-squares plane normal for point-cloud covariance).
   */
  solve(
    out: Jacobi3x3Workspace,
    symMat: Mat3,
    maxRotations = 24,
    relTolerance = 1e-7,
  ): Jacobi3x3Workspace {
    // Symmetrize upper/lower triangles in scalar registers
    let a00 = symMat[0];
    let a11 = symMat[4];
    let a22 = symMat[8];
    let a01 = 0.5 * (symMat[1] + symMat[3]);
    let a02 = 0.5 * (symMat[2] + symMat[6]);
    let a12 = 0.5 * (symMat[5] + symMat[7]);

    // Eigenvector columns start as identity
    let v00 = 1, v10 = 0, v20 = 0;
    let v01 = 0, v11 = 1, v21 = 0;
    let v02 = 0, v12 = 0, v22 = 1;

    const scale =
      Math.abs(a00) + Math.abs(a11) + Math.abs(a22) + Math.abs(a01) + Math.abs(a02) + Math.abs(a12);
    const thresh = (scale > 0 ? scale : 1) * relTolerance;

    let iter = 0;
    for (; iter < maxRotations; iter++) {
      const m01 = Math.abs(a01);
      const m02 = Math.abs(a02);
      const m12 = Math.abs(a12);

      // Select largest off-diagonal entry (max-pivot Jacobi converges quadratically for 3x3)
      if (m01 >= m02 && m01 >= m12) {
        if (m01 <= thresh) break;
        const tau = (a11 - a00) / (2 * a01);
        const absTau = tau < 0 ? -tau : tau;
        const t = (tau < 0 ? -1 : 1) / (absTau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        const next00 = a00 - t * a01;
        const next11 = a11 + t * a01;
        a00 = next00;
        a11 = next11;
        a01 = 0;

        const next02 = c * a02 - s * a12;
        const next12 = s * a02 + c * a12;
        a02 = next02;
        a12 = next12;

        const n00 = c * v00 - s * v01, n01 = s * v00 + c * v01;
        const n10 = c * v10 - s * v11, n11 = s * v10 + c * v11;
        const n20 = c * v20 - s * v21, n21 = s * v20 + c * v21;
        v00 = n00; v01 = n01;
        v10 = n10; v11 = n11;
        v20 = n20; v21 = n21;
      } else if (m02 >= m12) {
        if (m02 <= thresh) break;
        const tau = (a22 - a00) / (2 * a02);
        const absTau = tau < 0 ? -tau : tau;
        const t = (tau < 0 ? -1 : 1) / (absTau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        const next00 = a00 - t * a02;
        const next22 = a22 + t * a02;
        a00 = next00;
        a22 = next22;
        a02 = 0;

        const next01 = c * a01 - s * a12;
        const next12 = s * a01 + c * a12;
        a01 = next01;
        a12 = next12;

        const n00 = c * v00 - s * v02, n02 = s * v00 + c * v02;
        const n10 = c * v10 - s * v12, n12 = s * v10 + c * v12;
        const n20 = c * v20 - s * v22, n22 = s * v20 + c * v22;
        v00 = n00; v02 = n02;
        v10 = n10; v12 = n12;
        v20 = n20; v22 = n22;
      } else {
        if (m12 <= thresh) break;
        const tau = (a22 - a11) / (2 * a12);
        const absTau = tau < 0 ? -tau : tau;
        const t = (tau < 0 ? -1 : 1) / (absTau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        const next11 = a11 - t * a12;
        const next22 = a22 + t * a12;
        a11 = next11;
        a22 = next22;
        a12 = 0;

        const next01 = c * a01 - s * a02;
        const next02 = s * a01 + c * a02;
        a01 = next01;
        a02 = next02;

        const n01 = c * v01 - s * v02, n02 = s * v01 + c * v02;
        const n11 = c * v11 - s * v12, n12 = s * v11 + c * v12;
        const n21 = c * v21 - s * v22, n22 = s * v21 + c * v22;
        v01 = n01; v02 = n02;
        v11 = n11; v12 = n12;
        v21 = n21; v22 = n22;
      }
    }

    // Optimal 3-element sorting network (descending: l0 >= l1 >= l2)
    let l0 = a00, l1 = a11, l2 = a22;
    let flips = 0;
    let tmp: number;

    if (l0 < l1) {
      tmp = l0; l0 = l1; l1 = tmp;
      tmp = v00; v00 = v01; v01 = tmp;
      tmp = v10; v10 = v11; v11 = tmp;
      tmp = v20; v20 = v21; v21 = tmp;
      flips++;
    }
    if (l1 < l2) {
      tmp = l1; l1 = l2; l2 = tmp;
      tmp = v01; v01 = v02; v02 = tmp;
      tmp = v11; v11 = v12; v12 = tmp;
      tmp = v21; v21 = v22; v22 = tmp;
      flips++;
    }
    if (l0 < l1) {
      tmp = l0; l0 = l1; l1 = tmp;
      tmp = v00; v00 = v01; v01 = tmp;
      tmp = v10; v10 = v11; v11 = tmp;
      tmp = v20; v20 = v21; v21 = tmp;
      flips++;
    }

    // Preserve det(V) = +1 right-handedness when an odd number of column swaps occurred
    if ((flips & 1) === 1) {
      v02 = -v02;
      v12 = -v12;
      v22 = -v22;
    }

    out.eigenvalues[0] = l0;
    out.eigenvalues[1] = l1;
    out.eigenvalues[2] = l2;

    const ev = out.eigenvectors;
    ev[0] = v00; ev[1] = v10; ev[2] = v20;
    ev[3] = v01; ev[4] = v11; ev[5] = v21;
    ev[6] = v02; ev[7] = v12; ev[8] = v22;

    out.iterations = iter;
    return out;
  },

  /** Copy column `colIndex` (`0 | 1 | 2`, default `2` = smallest eigenvector) into `out`. */
  extractEigenvector(out: Vec3, ws: Jacobi3x3Workspace, colIndex: 0 | 1 | 2 = 2): Vec3 {
    const base = colIndex * 3;
    const ev = ws.eigenvectors;
    out[0] = ev[base];
    out[1] = ev[base + 1];
    out[2] = ev[base + 2];
    return out;
  },
} as const;
