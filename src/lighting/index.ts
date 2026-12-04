import { Vec3 } from '../math/index.js';

export type SHProjection = 'equirectangular' | 'hemisphere';

export interface LightingEstimatorOptions {
  width?: number;
  height?: number;
  sampleHz?: number;
  smoothingTau?: number;
  projection?: SHProjection;
  fovYRad?: number;
}

const CONTACT_FN =
  'float luminaContactShadow(vec2 xz,vec3 ld,float rad,float soft,float op){vec2 o=ld.xz/max(abs(ld.y),.35)*(rad*.25);return op*(1.-smoothstep(max(0.,1.-soft),1.,length((xz+o)/max(rad,1e-4))));}';

/** Compact GLSL ES 3.00 diffuse L2 SH irradiance + directional contact shadow functions. */
export const SH_IRRADIANCE_GLSL =
  'vec3 luminaIrradianceSH(vec3 n,vec3 sh[9]){vec3 c=.282095*sh[0]+.325735*(sh[1]*n.y+sh[2]*n.z+sh[3]*n.x)+.273137*(sh[4]*n.x*n.y+sh[5]*n.y*n.z+sh[7]*n.x*n.z)+.078848*sh[6]*(3.*n.z*n.z-1.)+.136569*sh[8]*(n.x*n.x-n.y*n.y);return max(c,vec3(0.));}' +
  CONTACT_FN;

export const SH_SHADOW_CATCHER_FRAG_GLSL =
  '#version 300 es\nprecision highp float;in vec2 vLocalXZ;uniform vec3 uLightDir;uniform float uRadius,uSoftness,uOpacity;out vec4 fragColor;' +
  CONTACT_FN +
  'void main(){fragColor=vec4(0.,0.,0.,luminaContactShadow(vLocalXZ,uLightDir,uRadius,uSoftness,uOpacity));}';

const SRGB_LUT = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  SRGB_LUT[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

const K0 = 0.28209479;
const K1 = 0.48860251;
const K20 = 1.09254843;
const K21 = 0.31539157;
const K22 = 0.54627422;

export function downsampleRgba(
  outRgba: Uint8ClampedArray,
  srcRgba: Uint8ClampedArray | Uint8Array,
  srcWidth: number,
  srcHeight: number,
  dstWidth: number,
  dstHeight: number,
): Uint8ClampedArray {
  const sxStep = srcWidth / dstWidth, syStep = srcHeight / dstHeight;
  let dst = 0;
  for (let y = 0; y < dstHeight; y++) {
    const rowOff = Math.min(srcHeight - 1, Math.floor((y + 0.5) * syStep)) * srcWidth;
    for (let x = 0; x < dstWidth; x++) {
      const s = (rowOff + Math.min(srcWidth - 1, Math.floor((x + 0.5) * sxStep))) << 2;
      outRgba[dst++] = srcRgba[s]; outRgba[dst++] = srcRgba[s + 1]; outRgba[dst++] = srcRgba[s + 2]; outRgba[dst++] = 255;
    }
  }
  return outRgba;
}

export function applySHToThreeCoefficients(
  targetCoeffs: ArrayLike<{ x: number; y: number; z: number }>,
  sh: Float32Array,
): void {
  for (let i = 0; i < 9; i++) {
    const o = i * 3, c = targetCoeffs[i];
    c.x = sh[o]; c.y = sh[o + 1]; c.z = sh[o + 2];
  }
}

export class SHLightingEstimator {
  readonly width: number;
  readonly height: number;
  readonly coeffs = new Float32Array(27);
  readonly targetCoeffs = new Float32Array(27);
  readonly dominantDirection: Vec3 = Vec3.create(0, 1, 0);
  readonly ambientColor: Vec3 = Vec3.create(0.2, 0.2, 0.2);
  readonly dominantColor: Vec3 = Vec3.create(1, 1, 1);

  private readonly lut: Float32Array;
  private readonly px: number;
  private readonly g: Float64Array; // [intervalMs, tau, lastMs, ready, dtSec]

  constructor(options: LightingEstimatorOptions = {}) {
    this.width = options.width ?? 32;
    this.height = options.height ?? 32;
    const px = (this.px = this.width * this.height);
    const hz = options.sampleHz ?? 12;
    this.g = new Float64Array([hz > 0 ? 1000 / hz : 0, options.smoothingTau ?? 0.15, -1e9, 0, 1 / 60]);
    this.lut = new Float32Array(px * 9);
    buildLut(this.lut, this.width, this.height, options.projection ?? 'hemisphere', options.fovYRad ?? Math.PI / 3);
  }

  update(rgba: Uint8ClampedArray | Uint8Array, nowMs = 0, dtSec = 1 / 60): boolean {
    const g = this.g;
    let sampled = false;
    if (g[3] === 0 || nowMs - g[2] >= g[0]) {
      extractSH(this.lut, this.targetCoeffs, rgba, this.px);
      g[2] = nowMs;
      sampled = true;
    }
    g[4] = dtSec;
    smoothSH(this.coeffs, this.targetCoeffs, this.ambientColor, this.dominantDirection, this.dominantColor, g);
    return sampled;
  }

  evaluateIrradiance(outRgb: Vec3, normal: Vec3): Vec3 {
    const nx = normal[0], ny = normal[1], nz = normal[2], c = this.coeffs;
    const xx = nx * nx - ny * ny, z2 = 3 * nz * nz - 1, xy = nx * ny, yz = ny * nz, xz = nx * nz;
    const a1 = K1 * (2 / 3), a20 = K20 * 0.25, a21 = K21 * 0.25, a22 = K22 * 0.25;
    for (let ch = 0; ch < 3; ch++) {
      const v =
        K0 * c[ch] +
        a1 * (c[3 + ch] * ny + c[6 + ch] * nz + c[9 + ch] * nx) +
        a20 * (c[12 + ch] * xy + c[15 + ch] * yz + c[21 + ch] * xz) +
        a21 * c[18 + ch] * z2 +
        a22 * c[24 + ch] * xx;
      outRgb[ch] = v > 0 ? v : 0;
    }
    return outRgb;
  }
}

function buildLut(lut: Float32Array, w: number, h: number, proj: SHProjection, fovY: number): void {
  const PI = Math.PI, tanY = Math.tan(fovY * 0.5), tanX = tanY * (w / h), eq = proj === 'equirectangular', dT = PI / h;
  let wSum = 0;
  for (let py = 0; py < h; py++) {
    const th = (py + 0.5) * dT, sinT = eq ? Math.sin(th) : 0, ndcY = 1 - ((py + 0.5) / h) * 2, dO = eq ? sinT : 1;
    for (let px = 0; px < w; px++) {
      let x: number, y: number, z: number;
      if (eq) {
        const phi = ((px + 0.5) / w - 0.5) * (2 * PI);
        x = sinT * Math.cos(phi); y = Math.cos(th); z = sinT * Math.sin(phi);
      } else {
        const rx = (((px + 0.5) / w) * 2 - 1) * tanX, ry = ndcY * tanY;
        const inv = 1 / Math.sqrt(rx * rx + ry * ry + 1);
        x = rx * inv; y = ry * inv; z = -inv;
      }
      const i = (py * w + px) * 9;
      lut[i] = K0 * dO; lut[i + 1] = K1 * y * dO; lut[i + 2] = K1 * z * dO; lut[i + 3] = K1 * x * dO;
      lut[i + 4] = K20 * x * y * dO; lut[i + 5] = K20 * y * z * dO; lut[i + 6] = K21 * (3 * z * z - 1) * dO;
      lut[i + 7] = K20 * x * z * dO; lut[i + 8] = K22 * (x * x - y * y) * dO;
      wSum += dO;
    }
  }
  if (wSum > 1e-8) {
    const norm = (4 * PI) / wSum;
    for (let i = 0; i < lut.length; i++) lut[i] *= norm;
  }
}

function extractSH(lut: Float32Array, tgt: Float32Array, rgba: Uint8ClampedArray | Uint8Array, px: number): void {
  for (let i = 0; i < 27; i++) tgt[i] = 0;
  for (let p = 0; p < px; p++) {
    const p4 = p << 2, r = SRGB_LUT[rgba[p4]], g = SRGB_LUT[rgba[p4 + 1]], b = SRGB_LUT[rgba[p4 + 2]], base = p * 9;
    for (let k = 0; k < 9; k++) {
      const w = lut[base + k], k3 = k * 3;
      tgt[k3] += r * w; tgt[k3 + 1] += g * w; tgt[k3 + 2] += b * w;
    }
  }
}

function smoothSH(
  c: Float32Array, tgt: Float32Array, amb: Vec3, domDir: Vec3, domCol: Vec3, g: Float64Array,
): void {
  const tau = g[1], dt = g[4], alpha = g[3] === 0 || tau <= 1e-4 ? 1 : 1 - Math.exp((dt > 0 ? -dt : 0) / tau);
  g[3] = 1;
  for (let i = 0; i < 27; i++) c[i] += alpha * (tgt[i] - c[i]);
  amb[0] = Math.max(0, c[0] * K0); amb[1] = Math.max(0, c[1] * K0); amb[2] = Math.max(0, c[2] * K0);

  const lx = lum(c, 9), ly = lum(c, 3), lz = lum(c, 6);
  const lenSq = lx * lx + ly * ly + lz * lz;
  if (lenSq > 1e-12) {
    const inv = 1 / Math.sqrt(lenSq), dx = lx * inv, dy = ly * inv, dz = lz * inv;
    Vec3.set(domDir, dx, dy, dz);
    for (let ch = 0; ch < 3; ch++) domCol[ch] = Math.max(0, (c[9 + ch] * dx + c[3 + ch] * dy + c[6 + ch] * dz) * K1);
  }
}

function lum(c: Float32Array, o: number): number {
  return 0.2126 * c[o] + 0.7152 * c[o + 1] + 0.0722 * c[o + 2];
}
