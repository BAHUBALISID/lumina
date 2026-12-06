import type { Vec3 } from '../math/index.js';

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

/** Skin/surface-tinted directional contact shadow shader for jewelry on skin (`uShadowColor`). */
export const SH_TINTED_SHADOW_CATCHER_FRAG_GLSL =
  '#version 300 es\nprecision highp float;in vec2 vLocalXZ;uniform vec3 uLightDir,uShadowColor;uniform float uRadius,uSoftness,uOpacity;out vec4 fragColor;' +
  CONTACT_FN +
  'void main(){fragColor=vec4(uShadowColor,luminaContactShadow(vLocalXZ,uLightDir,uRadius,uSoftness,uOpacity));}';

export interface SpecularEnvMapOptions {
  width?: number;
  height?: number;
  sourceWidth?: number;
  sourceHeight?: number;
  sampleHz?: number;
  smoothingTau?: number;
  studioBoost?: number;
  warmTint?: number;
}

export interface ContactShadowUniformTarget {
  uLightDir?: { value: { set?(x: number, y: number, z: number): unknown; x?: number; y?: number; z?: number } | Float32Array };
  uShadowColor?: { value: { set?(x: number, y: number, z: number): unknown; r?: number; g?: number; b?: number } | Float32Array };
  uRadius?: { value: number };
  uSoftness?: { value: number };
  uOpacity?: { value: number };
}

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
  readonly dominantDirection: Vec3 = new Float32Array([0, 1, 0]);
  readonly ambientColor: Vec3 = new Float32Array([0.2, 0.2, 0.2]);
  readonly dominantColor: Vec3 = new Float32Array([1, 1, 1]);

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
  tgt.fill(0);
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
  for (let ch = 0; ch < 3; ch++) amb[ch] = Math.max(0, c[ch] * K0);

  const lx = lum(c, 9), ly = lum(c, 3), lz = lum(c, 6);
  const lenSq = lx * lx + ly * ly + lz * lz;
  if (lenSq > 1e-12) {
    const inv = 1 / Math.sqrt(lenSq), dx = lx * inv, dy = ly * inv, dz = lz * inv;
    domDir[0] = dx; domDir[1] = dy; domDir[2] = dz;
    for (let ch = 0; ch < 3; ch++) domCol[ch] = Math.max(0, (c[9 + ch] * dx + c[3 + ch] * dy + c[6 + ch] * dz) * K1);
  }
}

function lum(c: Float32Array, o: number): number {
  return 0.2126 * c[o] + 0.7152 * c[o + 1] + 0.0722 * c[o + 2];
}

const ENV_GRID_W = 16;
const ENV_GRID_H = 8;

/**
 * Equirectangular reflection map builder combining downsampled camera feed, warm room bounce,
 * and crisp studio softbox specular lobes so metallic gold/diamonds gleam in `PMREMGenerator`.
 */
export class SpecularEnvMapEstimator {
  readonly width: number;
  readonly height: number;
  readonly sourceWidth: number;
  readonly sourceHeight: number;
  readonly rgba: Uint8ClampedArray;
  readonly floatRgba: Float32Array;

  private readonly targetFloat: Float32Array;
  private readonly dirLut: Float32Array;
  private readonly uvLut: Float32Array;
  private readonly smallGrid: Float32Array;
  private readonly g: Float64Array; // [intervalMs, tau, lastMs, ready, studioBoost, warmTint]

  constructor(options: SpecularEnvMapOptions = {}) {
    const w = (this.width = options.width ?? 64);
    const h = (this.height = options.height ?? 32);
    this.sourceWidth = options.sourceWidth ?? 32;
    this.sourceHeight = options.sourceHeight ?? 32;
    const px = w * h;
    this.rgba = new Uint8ClampedArray(px * 4);
    this.floatRgba = new Float32Array(px * 4);
    this.targetFloat = new Float32Array(px * 4);
    this.dirLut = new Float32Array(px * 3);
    this.uvLut = new Float32Array(px * 2);
    this.smallGrid = new Float32Array(ENV_GRID_W * ENV_GRID_H * 3);

    const hz = options.sampleHz ?? 12;
    this.g = new Float64Array([
      hz > 0 ? 1000 / hz : 0,
      options.smoothingTau ?? 0.18,
      -1e9,
      0,
      options.studioBoost ?? 0.65,
      options.warmTint ?? 0.12,
      1 / 60,
    ]);

    for (let y = 0; y < h; y++) {
      const v = (y + 0.5) / h;
      const theta = v * Math.PI;
      const sinT = Math.sin(theta);
      const cosT = Math.cos(theta);
      for (let x = 0; x < w; x++) {
        const u = (x + 0.5) / w;
        const phi = (u - 0.5) * 2 * Math.PI;
        const idx = y * w + x;
        const d3 = idx * 3;
        const dx = sinT * Math.cos(phi);
        const dy = cosT;
        const dz = sinT * Math.sin(phi);
        this.dirLut[d3] = dx;
        this.dirLut[d3 + 1] = dy;
        this.dirLut[d3 + 2] = dz;
        const u2 = idx << 1;
        this.uvLut[u2] = 0.5 + Math.atan2(dx, -dz) / (2 * Math.PI);
        this.uvLut[u2 + 1] = 0.5 - Math.asin(dy < -1 ? -1 : dy > 1 ? 1 : dy) / Math.PI;
      }
    }
  }

  /**
   * Update equirectangular RGBA + HDR reflection buffers from camera feed and SH lighting estimate.
   * Zero heap allocations inside `requestAnimationFrame`.
   */
  updateEquirectEnvRgba(
    srcRgba: Uint8ClampedArray | Uint8Array,
    dominantDir: Vec3,
    ambientRgb: Vec3,
    dominantRgb?: Vec3,
    nowMs?: number,
    dtSec?: number,
  ): boolean {
    const g = this.g;
    const now = nowMs !== undefined ? nowMs : 0;
    const dt = dtSec !== undefined ? dtSec : 1 / 60;
    let sampled = false;
    if (g[3] === 0 || now - g[2] >= g[0]) {
      this.synthesizeTarget(srcRgba, dominantDir, ambientRgb, dominantRgb);
      g[2] = now;
      sampled = true;
    }
    g[6] = dt;
    smoothEnvRgba(this.floatRgba, this.targetFloat, this.rgba, g);
    return sampled;
  }

  private synthesizeTarget(
    srcRgba: Uint8ClampedArray | Uint8Array,
    domDir: Vec3,
    amb: Vec3,
    domCol?: Vec3,
  ): void {
    const sw = this.sourceWidth;
    const sh = this.sourceHeight;
    const grid = this.smallGrid;
    grid.fill(0);

    const bxStep = sw / ENV_GRID_W;
    const byStep = sh / ENV_GRID_H;
    for (let gy = 0; gy < ENV_GRID_H; gy++) {
      const y0 = Math.floor(gy * byStep);
      const y1 = Math.max(y0 + 1, Math.floor((gy + 1) * byStep));
      for (let gx = 0; gx < ENV_GRID_W; gx++) {
        const x0 = Math.floor(gx * bxStep);
        const x1 = Math.max(x0 + 1, Math.floor((gx + 1) * bxStep));
        let sr = 0, sg = 0, sb = 0, cnt = 0;
        for (let py = y0; py < y1 && py < sh; py++) {
          const row = py * sw;
          for (let px = x0; px < x1 && px < sw; px++) {
            const p4 = (row + px) << 2;
            sr += SRGB_LUT[srcRgba[p4]];
            sg += SRGB_LUT[srcRgba[p4 + 1]];
            sb += SRGB_LUT[srcRgba[p4 + 2]];
            cnt++;
          }
        }
        const inv = cnt > 0 ? 1 / cnt : 0;
        const go = (gy * ENV_GRID_W + gx) * 3;
        grid[go] = sr * inv;
        grid[go + 1] = sg * inv;
        grid[go + 2] = sb * inv;
      }
    }

    const boost = this.g[4];
    const warm = this.g[5];
    const kx = domDir[0], ky = domDir[1], kz = domDir[2];
    const kr = domCol ? domCol[0] : 1.0;
    const kg = domCol ? domCol[1] : 0.96;
    const kb = domCol ? domCol[2] : 0.88;
    const ar = amb[0], ag = amb[1], ab = amb[2];
    // Rim softbox mirrored on azimuth for balanced studio jewelry glint
    const rx0 = -kx * 0.75, ry0 = Math.max(0.25, ky * 0.6 + 0.35), rz0 = -kz * 0.75;
    const rInv = 1 / Math.sqrt(rx0 * rx0 + ry0 * ry0 + rz0 * rz0);
    const rx = rx0 * rInv, ry = ry0 * rInv, rz = rz0 * rInv;

    const pxCount = this.width * this.height;
    const dir = this.dirLut;
    const uv = this.uvLut;
    const tgt = this.targetFloat;

    for (let i = 0; i < pxCount; i++) {
      const i2 = i << 1;
      const fx = uv[i2] * (ENV_GRID_W - 1);
      const fy = uv[i2 + 1] * (ENV_GRID_H - 1);
      const x0 = fx | 0, y0 = fy | 0;
      const x1 = x0 + 1 < ENV_GRID_W ? x0 + 1 : ENV_GRID_W - 1;
      const y1 = y0 + 1 < ENV_GRID_H ? y0 + 1 : ENV_GRID_H - 1;
      const tx = fx - x0, ty = fy - y0;
      const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
      const g00 = (y0 * ENV_GRID_W + x0) * 3, g10 = (y0 * ENV_GRID_W + x1) * 3;
      const g01 = (y1 * ENV_GRID_W + x0) * 3, g11 = (y1 * ENV_GRID_W + x1) * 3;

      const rr = grid[g00] * w00 + grid[g10] * w10 + grid[g01] * w01 + grid[g11] * w11;
      const rg = grid[g00 + 1] * w00 + grid[g10 + 1] * w10 + grid[g01 + 1] * w01 + grid[g11 + 1] * w11;
      const rb = grid[g00 + 2] * w00 + grid[g10 + 2] * w10 + grid[g01 + 2] * w01 + grid[g11 + 2] * w11;

      const i3 = i * 3;
      const dx = dir[i3], dy = dir[i3 + 1], dz = dir[i3 + 2];
      const ndl = dx * kx + dy * ky + dz * kz;
      const keyPos = ndl > 0 ? ndl : 0;
      const softbox = keyPos * keyPos;
      const lobe1 = softbox * softbox * softbox * softbox; // ^8
      const lobe2 = lobe1 * lobe1 * lobe1; // ^24 crisp studio softbox highlight
      const key = (lobe1 * 0.32 + lobe2 * 1.45) * boost;

      const ndr = dx * rx + dy * ry + dz * rz;
      const rim = ndr > 0 ? Math.pow(ndr, 10) * boost * 0.45 : 0;
      const bounce = dy < 0 ? -dy * warm : 0;
      const sky = dy > 0 ? dy * 0.1 : 0;

      const o4 = i << 2;
      tgt[o4] = rr * 0.55 + ar * 0.45 + kr * (key + rim) + bounce * 1.15 + sky * 0.9;
      tgt[o4 + 1] = rg * 0.55 + ag * 0.45 + kg * (key + rim) + bounce * 0.85 + sky * 0.95;
      tgt[o4 + 2] = rb * 0.55 + ab * 0.45 + kb * (key + rim) + bounce * 0.62 + sky * 1.05;
      tgt[o4 + 3] = 1;
    }
  }
}

function smoothEnvRgba(
  f: Float32Array,
  tgt: Float32Array,
  out: Uint8ClampedArray,
  g: Float64Array,
): void {
  const tau = g[1], dt = g[6];
  const alpha = g[3] === 0 || tau <= 1e-4 ? 1 : 1 - Math.exp((dt > 0 ? -dt : 0) / tau);
  g[3] = 1;
  const len = f.length;
  for (let i = 0; i < len; i += 4) {
    for (let ch = 0; ch < 3; ch++) {
      const v = f[i + ch] + alpha * (tgt[i + ch] - f[i + ch]);
      f[i + ch] = v;
      const tone = v / (1 + 0.12 * v);
      const c = tone <= 0 ? 0 : tone >= 1 ? 1 : tone;
      const s = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
      out[i + ch] = (s * 255 + 0.5) | 0;
    }
    f[i + 3] = 1;
    out[i + 3] = 255;
  }
}

/** Sync a Three.js `DataTexture` (`PMREMGenerator.fromEquirectangular(tex)`) from `SpecularEnvMapEstimator`. */
export function applyEquirectEnvToThreeTexture(
  tex: { image: { data: Uint8ClampedArray | Uint8Array; width: number; height: number }; needsUpdate: boolean },
  env: SpecularEnvMapEstimator,
): void {
  if (tex.image.data !== env.rgba && tex.image.data.length === env.rgba.length) {
    tex.image.data.set(env.rgba);
  }
  tex.image.width = env.width;
  tex.image.height = env.height;
  tex.needsUpdate = true;
}

/**
 * Update Three.js ShaderMaterial / RawShaderMaterial uniforms for `SH_SHADOW_CATCHER_FRAG_GLSL`
 * or `SH_TINTED_SHADOW_CATCHER_FRAG_GLSL` with skin-toned shadow darkening (`0` allocations).
 */
export function updateContactShadowUniforms(
  uniforms: ContactShadowUniformTarget,
  lighting: SHLightingEstimator,
  radius = 0.025,
  softness = 0.45,
  opacity = 0.36,
  skinShadowR = 0.24,
  skinShadowG = 0.11,
  skinShadowB = 0.07,
): void {
  const ld = lighting.dominantDirection;
  if (uniforms.uLightDir) {
    const v = uniforms.uLightDir.value;
    if (v instanceof Float32Array) { v[0] = ld[0]; v[1] = ld[1]; v[2] = ld[2]; }
    else if (v.set) v.set(ld[0], ld[1], ld[2]);
    else { v.x = ld[0]; v.y = ld[1]; v.z = ld[2]; }
  }
  if (uniforms.uShadowColor) {
    const v = uniforms.uShadowColor.value;
    if (v instanceof Float32Array) { v[0] = skinShadowR; v[1] = skinShadowG; v[2] = skinShadowB; }
    else if (v.set) v.set(skinShadowR, skinShadowG, skinShadowB);
    else { v.r = skinShadowR; v.g = skinShadowG; v.b = skinShadowB; }
  }
  if (uniforms.uRadius) uniforms.uRadius.value = radius;
  if (uniforms.uSoftness) uniforms.uSoftness.value = softness;
  if (uniforms.uOpacity) uniforms.uOpacity.value = opacity;
}
