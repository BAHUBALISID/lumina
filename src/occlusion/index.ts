import { Mat4, Quat, Vec3, type Mat3 } from '../math/index.js';

export interface OcclusionOptions {
  /** Guide RGB resolution width for CPU reference / uniform helpers. */
  width: number;
  /** Guide RGB resolution height for CPU reference / uniform helpers. */
  height: number;
  /** Separable 1D kernel half-width in pixels (default: `4` -> 9+9 taps). */
  radius?: number;
  /** Spatial Gaussian sigma in pixels (default: `2.0`). */
  sigmaSpatial?: number;
  /** Normalized RGB edge-stopping sigma `[0..1]` (default: `0.06`). */
  sigmaColor?: number;
}

/** Minimal full-screen triangle vertex shader in GLSL ES 3.00 (draw 3 vertices with no VBO). */
export const OCCLUSION_VERTEX_GLSL =
  '#version 300 es\nout vec2 vUv;void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);vUv=p;gl_Position=vec4(p*2.-1.,0.,1.);}';

/** Separable 1D Joint Bilateral Depth Refiner fragment shader in GLSL ES 3.00. */
export const JOINT_BILATERAL_PASS_GLSL =
  '#version 300 es\nprecision highp float;in vec2 vUv;uniform sampler2D uDepthTex,uColorTex;uniform vec2 uTexelStep;uniform int uRadius,uPackedUint16;uniform float uInvTwoSigmaS2,uInvTwoSigmaC2,uRawToMeters;out vec4 fragColor;' +
  'float readD(vec2 u){vec4 d=texture(uDepthTex,clamp(u,0.,1.));return (uPackedUint16!=0?d.r*255.+d.a*65280.:d.r)*uRawToMeters;}' +
  'void main(){vec3 c0=texture(uColorTex,vUv).rgb;float d0=readD(vUv),ws=0.,ds=0.;for(int i=-12;i<=12;i++){if(abs(i)>uRadius)continue;vec2 u=vUv+float(i)*uTexelStep;float d=readD(u);if(d<=0.)continue;vec3 dc=texture(uColorTex,u).rgb-c0;float w=exp(-float(i*i)*uInvTwoSigmaS2-dot(dc,dc)*uInvTwoSigmaC2);ds+=d*w;ws+=w;}float o=ws>1e-6?ds/ws:d0;fragColor=vec4(o,o,o,1.);}';

/** Anti-aliased occlusion alpha mask fragment shader in GLSL ES 3.00. */
export const OCCLUSION_MASK_GLSL =
  '#version 300 es\nprecision highp float;in vec2 vUv;uniform sampler2D uRefinedDepthTex,uVirtualDepthTex;uniform float uNear,uFar,uSoftnessMeters;out vec4 fragColor;' +
  'void main(){float r=texture(uRefinedDepthTex,vUv).r,v=texture(uVirtualDepthTex,vUv).r;if(v>=.9999){fragColor=vec4(0.);return;}float vz=(2.*uNear*uFar)/max(uFar+uNear-(v*2.-1.)*(uFar-uNear),1e-5);float a=r<=1e-4?1.:1.-smoothstep(r-uSoftnessMeters,r+uSoftnessMeters,vz);fragColor=vec4(a);}';

/** Vertex shader for 3D body proxy occluders computing view-space normal, view vector, and screen UV. */
export const OCCLUDER_SOFT_EDGE_VERTEX_GLSL =
  '#version 300 es\nin vec3 position,normal;uniform mat4 modelViewMatrix,projectionMatrix;uniform mat3 normalMatrix;out vec3 vNormalView,vViewPos;out vec2 vScreenUv;' +
  'void main(){vec4 mv=modelViewMatrix*vec4(position,1.);vViewPos=mv.xyz;vNormalView=normalize(normalMatrix*normal);vec4 clip=projectionMatrix*mv;vScreenUv=clip.xy/max(clip.w,1e-5)*.5+.5;gl_Position=clip;}';

/**
 * Grazing-angle Fresnel silhouette feathering fragment shader in GLSL ES 3.00 for RGB-camera
 * finger/wrist/neck occluder meshes (`dot(N, V)` edge feather + optional refined mask/camera cutout).
 */
export const OCCLUDER_SOFT_EDGE_GLSL =
  '#version 300 es\nprecision highp float;in vec3 vNormalView,vViewPos;in vec2 vScreenUv;uniform sampler2D uMaskTex,uBgTex;uniform float uEdgeFeather,uFeatherPower;uniform int uHasMask,uHasBgTex;out vec4 fragColor;' +
  'void main(){float ndv=clamp(abs(dot(normalize(vNormalView),normalize(-vViewPos))),0.,1.);float f=smoothstep(0.,max(uEdgeFeather,1e-4),pow(ndv,max(uFeatherPower,.1)));float m=uHasMask!=0?texture(uMaskTex,clamp(vScreenUv,0.,1.)).r:1.;vec3 c=uHasBgTex!=0?texture(uBgTex,clamp(vScreenUv,0.,1.)).rgb:vec3(0.);fragColor=vec4(c,f*m);}';

/** Standard Three.js depth-only hider material properties (`colorWrite: false, depthWrite: true`). */
export const OCCLUDER_DEPTH_MATERIAL_RECIPE = {
  colorWrite: false,
  depthWrite: true,
  transparent: false,
} as const;

/** Feathered silhouette compositor material properties for `OCCLUDER_SOFT_EDGE_GLSL`. */
export const OCCLUDER_SOFT_EDGE_MATERIAL_RECIPE = {
  colorWrite: true,
  depthWrite: true,
  transparent: true,
} as const;

export interface OccluderTransform {
  readonly position: Vec3;
  readonly quaternion: Quat;
  readonly scale: Vec3;
  readonly matrix: Mat4;
  readonly radiusTop: number;
  readonly radiusBottom: number;
  readonly length: number;
  /** Backed scalar metrics `[radiusTop, radiusBottom, length]` (avoids V8 HeapNumber boxing). */
  readonly metrics: Float64Array;
}

export interface HeadNeckOccluderState {
  readonly headCenter: Vec3;
  readonly headQuaternion: Quat;
  readonly headRadii: Vec3;
  readonly neckCenter: Vec3;
  readonly neckQuaternion: Quat;
  readonly neckRadiusTop: number;
  readonly neckRadiusBottom: number;
  readonly neckLength: number;
  readonly metrics: Float64Array;
}

export interface TaperedCapsuleBuffers {
  readonly radialSegments: number;
  readonly capRings: number;
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  readonly indices: Uint16Array;
}

export interface OcclusionUniformDescriptor {
  uTexelStep: Float32Array;
  uRadius: number;
  uInvTwoSigmaS2: number;
  uInvTwoSigmaC2: number;
  uRawToMeters: number;
  uPackedUint16: number;
}

/** Create pass 1 (horizontal) and pass 2 (vertical) uniform descriptors for WebGL2 / Three.js. */
export function createSeparableOcclusionUniforms(
  width: number,
  height: number,
  radius = 4,
  sigmaSpatial = 2.0,
  sigmaColor = 0.06,
  rawToMeters = 0.001,
  packedUint16 = true,
): { horizontal: OcclusionUniformDescriptor; vertical: OcclusionUniformDescriptor } {
  const inv2S = 1 / (2 * sigmaSpatial * sigmaSpatial), inv2C = 1 / (2 * sigmaColor * sigmaColor);
  return {
    horizontal: {
      uTexelStep: new Float32Array([1 / width, 0]),
      uRadius: radius,
      uInvTwoSigmaS2: inv2S,
      uInvTwoSigmaC2: inv2C,
      uRawToMeters: rawToMeters,
      uPackedUint16: packedUint16 ? 1 : 0,
    },
    vertical: {
      uTexelStep: new Float32Array([0, 1 / height]),
      uRadius: radius,
      uInvTwoSigmaS2: inv2S,
      uInvTwoSigmaC2: inv2C,
      uRawToMeters: 1.0,
      uPackedUint16: 0,
    },
  };
}

/** Zero-allocation CPU reference / software fallback for 2-pass separable Joint Bilateral depth refinement. */
export class OcclusionDepthRefiner {
  readonly width: number;
  readonly height: number;
  readonly radius: number;
  readonly refinedDepth: Float32Array;
  readonly alphaMask: Float32Array;

  private readonly tmp: Float32Array;
  private readonly guide: Float32Array;
  private readonly sw: Float32Array;
  private readonly inv2C: number;

  constructor(options: OcclusionOptions) {
    const w = (this.width = options.width), h = (this.height = options.height), r = (this.radius = options.radius ?? 4);
    const sigmaS = options.sigmaSpatial ?? 2.0, sigmaC = options.sigmaColor ?? 0.06, n = w * h;

    this.refinedDepth = new Float32Array(n);
    this.alphaMask = new Float32Array(n);
    this.tmp = new Float32Array(n);
    this.guide = new Float32Array(n * 3);
    this.sw = new Float32Array(r * 2 + 1);

    const inv2S = 1 / (2 * sigmaS * sigmaS);
    for (let k = -r; k <= r; k++) this.sw[k + r] = Math.exp(-k * k * inv2S);
    this.inv2C = 1 / (2 * sigmaC * sigmaC);
  }

  /** Run horizontal + vertical separable Joint Bilateral filtering (`this.refinedDepth`). Zero allocations. */
  refine(rgba: Uint8ClampedArray | Uint8Array, rawDepthMeters: Float32Array): Float32Array {
    const w = this.width, h = this.height;
    loadRgbGuide(rgba, this.guide, w * h);
    runBilateral1D(rawDepthMeters, this.tmp, this.guide, this.sw, this.inv2C, w, h, this.radius, true, true);
    runBilateral1D(this.tmp, this.refinedDepth, this.guide, this.sw, this.inv2C, w, h, this.radius, false, true);
    return this.refinedDepth;
  }

  /**
   * Refine a low-res MediaPipe selfie/hand segmentation mask (`[0..1]`) along RGB edges via
   * 2-pass separable Joint Bilateral filtering (`this.alphaMask`). Zero heap allocations.
   */
  refineMask(rgba: Uint8ClampedArray | Uint8Array, rawMask01: Float32Array): Float32Array {
    const w = this.width, h = this.height;
    loadRgbGuide(rgba, this.guide, w * h);
    runBilateral1D(rawMask01, this.tmp, this.guide, this.sw, this.inv2C, w, h, this.radius, true, false);
    runBilateral1D(this.tmp, this.alphaMask, this.guide, this.sw, this.inv2C, w, h, this.radius, false, false);
    return this.alphaMask;
  }

  /** Compute anti-aliased visibility alpha (`1.0` visible, `0.0` occluded) into `this.alphaMask`. */
  computeAlphaMask(virtualDepthMeters: Float32Array, softnessMeters = 0.03): Float32Array {
    const n = this.width * this.height;
    const real = this.refinedDepth;
    const mask = this.alphaMask;
    const twoSoft = softnessMeters * 2;
    for (let i = 0; i < n; i++) {
      const rz = real[i];
      if (rz <= 1e-4) {
        mask[i] = 1;
      } else {
        let t = twoSoft > 1e-6 ? (virtualDepthMeters[i] - (rz - softnessMeters)) / twoSoft : virtualDepthMeters[i] >= rz ? 1 : 0;
        if (t < 0) t = 0;
        else if (t > 1) t = 1;
        mask[i] = 1 - t * t * (3 - 2 * t);
      }
    }
    return mask;
  }
}

function runBilateral1D(
  src: Float32Array,
  dst: Float32Array,
  guide: Float32Array,
  sw: Float32Array,
  inv2C: number,
  w: number,
  h: number,
  r: number,
  horizontal: boolean,
  skipZero: boolean,
): void {
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const idx = row + x;
      const c3 = idx * 3;
      const cr = guide[c3], cg = guide[c3 + 1], cb = guide[c3 + 2];
      let wSum = 0;
      let dSum = 0;

      for (let k = -r; k <= r; k++) {
        const lim = (horizontal ? w : h) - 1, c = (horizontal ? x : y) + k;
        const cl = c < 0 ? 0 : c > lim ? lim : c;
        const sIdx = horizontal ? row + cl : cl * w + x;
        const d = src[sIdx];
        if (skipZero && d <= 0) continue;
        const s3 = sIdx * 3;
        const dr = guide[s3] - cr;
        const dg = guide[s3 + 1] - cg;
        const db = guide[s3 + 2] - cb;
        const weight = sw[k + r] * Math.exp(-(dr * dr + dg * dg + db * db) * inv2C);
        dSum += d * weight;
        wSum += weight;
      }
      dst[idx] = wSum > 1e-8 ? dSum / wSum : src[idx];
    }
  }
}

function loadRgbGuide(rgba: Uint8ClampedArray | Uint8Array, guide: Float32Array, n: number): void {
  const inv = 1 / 255;
  for (let i = 0; i < n; i++) {
    const i4 = i << 2, i3 = i * 3;
    guide[i3] = rgba[i4] * inv;
    guide[i3 + 1] = rgba[i4 + 1] * inv;
    guide[i3 + 2] = rgba[i4 + 2] * inv;
  }
}

/** Allocate a persistent `OccluderTransform` for zero-alloc per-frame anatomical occluder updates. */
export function createOccluderTransform(): OccluderTransform {
  const metrics = new Float64Array([0.008, 0.01, 0.03]);
  return {
    position: Vec3.create(),
    quaternion: Quat.create(),
    scale: Vec3.create(1, 1, 1),
    matrix: Mat4.create(),
    metrics,
    get radiusTop() { return metrics[0]; },
    get radiusBottom() { return metrics[1]; },
    get length() { return metrics[2]; },
  };
}

/** Allocate a persistent `HeadNeckOccluderState` for zero-alloc earring/necklace occlusion updates. */
export function createHeadNeckOccluderState(): HeadNeckOccluderState {
  const metrics = new Float64Array([0.052, 0.064, 0.14]);
  return {
    headCenter: Vec3.create(),
    headQuaternion: Quat.create(),
    headRadii: Vec3.create(0.075, 0.105, 0.095),
    neckCenter: Vec3.create(),
    neckQuaternion: Quat.create(),
    metrics,
    get neckRadiusTop() { return metrics[0]; },
    get neckRadiusBottom() { return metrics[1]; },
    get neckLength() { return metrics[2]; },
  };
}

/**
 * Align and position `out` (using `out.radiusBottom`, `out.radiusTop`, `out.scale[2]`) along
 * `start -> end` with zero Float64 arguments or trig calls across boundaries. Zero allocations.
 */
export function updateSegmentOccluderTransform(
  start: Vec3,
  end: Vec3,
  out: OccluderTransform,
): OccluderTransform {
  const dx = end[0] - start[0], dy = end[1] - start[1], dz = end[2] - start[2];
  const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
  out.position[0] = 0.5 * (start[0] + end[0]);
  out.position[1] = 0.5 * (start[1] + end[1]);
  out.position[2] = 0.5 * (start[2] + end[2]);
  out.metrics[2] = len;

  const q = out.quaternion;
  if (len <= 1e-9) {
    Quat.identity(q);
  } else {
    const invL = 1 / len;
    const ux = dx * invL, uy = dy * invL, uz = dz * invL;
    const w = 1 + uy;
    if (w <= 1e-6) {
      q[0] = 0; q[1] = 0; q[2] = 1; q[3] = 0;
    } else {
      const nInv = 1 / Math.sqrt(uz * uz + ux * ux + w * w);
      q[0] = uz * nInv; q[1] = 0; q[2] = -ux * nInv; q[3] = w * nInv;
    }
  }

  const aspectXZ = out.scale[2];
  out.scale[0] = 1;
  out.scale[1] = 1;
  Mat4.fromRotationTranslation(out.matrix, q, out.position);
  if (aspectXZ !== 1) {
    out.matrix[8] *= aspectXZ;
    out.matrix[9] *= aspectXZ;
    out.matrix[10] *= aspectXZ;
  }
  return out;
}

/**
 * Orient and position a tapered `+Y` cylinder/capsule occluder between joint `start` and `end`.
 * Zero heap allocations.
 */
export function computeSegmentOccluderTransform(
  start: Vec3,
  end: Vec3,
  radiusStart: number,
  radiusEnd: number,
  out: OccluderTransform,
  aspectXZ?: number,
): OccluderTransform {
  out.metrics[1] = radiusStart;
  out.metrics[0] = radiusEnd;
  out.scale[2] = aspectXZ !== undefined ? aspectXZ : 1;
  return updateSegmentOccluderTransform(start, end, out);
}

/**
 * Compute anatomical head ellipsoid + cylindrical neck proxy occluder transforms from 6-DoF
 * head pose `(R, t)` (in OpenCV or Three.js coordinates matching `R, t`). Zero allocations.
 */
export function computeHeadNeckOccluders(
  headR: Mat3,
  headT: Vec3,
  out: HeadNeckOccluderState,
  cvDownIsPositiveY?: boolean,
): HeadNeckOccluderState {
  const cvDown = cvDownIsPositiveY !== false;
  const downSign = cvDown ? 1 : -1;
  // Head center offset: slightly behind bridge/nose (+0.085m back), neck drop below chin
  const hz = cvDown ? 0.085 : -0.085;
  const hyHead = downSign * 0.015;
  out.headCenter[0] = headT[0] + headR[3] * hyHead + headR[6] * hz;
  out.headCenter[1] = headT[1] + headR[4] * hyHead + headR[7] * hz;
  out.headCenter[2] = headT[2] + headR[5] * hyHead + headR[8] * hz;
  Quat.fromMat3(out.headQuaternion, headR);

  const hyNeck = downSign * 0.145;
  const hzNeck = cvDown ? 0.088 : -0.088;
  out.neckCenter[0] = headT[0] + headR[3] * hyNeck + headR[6] * hzNeck;
  out.neckCenter[1] = headT[1] + headR[4] * hyNeck + headR[7] * hzNeck;
  out.neckCenter[2] = headT[2] + headR[5] * hyNeck + headR[8] * hzNeck;
  Quat.copy(out.neckQuaternion, out.headQuaternion);
  return out;
}

/** Allocate indexed triangle buffers for a tapered anatomical finger/limb capsule (init only). */
export function createTaperedCapsuleBuffers(radialSegments = 16, capRings = 4): TaperedCapsuleBuffers {
  const rings = capRings * 2 + 2;
  const cols = radialSegments + 1;
  const vCount = rings * cols;
  const qCount = (rings - 1) * radialSegments;
  const buf: TaperedCapsuleBuffers = {
    radialSegments,
    capRings,
    positions: new Float32Array(vCount * 3),
    normals: new Float32Array(vCount * 3),
    indices: new Uint16Array(qCount * 6),
  };
  let ii = 0;
  for (let r = 0; r < rings - 1; r++) {
    for (let s = 0; s < radialSegments; s++) {
      const a = r * cols + s, b = a + cols;
      buf.indices[ii++] = a; buf.indices[ii++] = b; buf.indices[ii++] = a + 1;
      buf.indices[ii++] = b; buf.indices[ii++] = b + 1; buf.indices[ii++] = a + 1;
    }
  }
  return updateTaperedCapsuleBuffers(buf, 0.008, 0.01, 0.03);
}

/**
 * Update tapered capsule vertices and normals in place for changing finger `(radiusTop, radiusBottom, length)`
 * without reallocating geometry buffers (`0` allocations).
 */
export function updateTaperedCapsuleBuffers(
  buf: TaperedCapsuleBuffers,
  radiusTop: number,
  radiusBottom: number,
  length: number,
): TaperedCapsuleBuffers {
  const segs = buf.radialSegments;
  const cap = buf.capRings;
  const cols = segs + 1;
  const halfLen = length * 0.5;
  const pos = buf.positions;
  const nrm = buf.normals;
  let vi = 0;
  const totalRings = cap * 2 + 2;
  for (let r = 0; r < totalRings; r++) {
    let rad: number, py: number, ny: number, nr: number;
    if (r <= cap) {
      const a = (r / cap) * (Math.PI * 0.5);
      nr = Math.sin(a);
      ny = -Math.cos(a);
      rad = radiusBottom * nr;
      py = -halfLen + radiusBottom * ny;
    } else {
      const topIdx = r - (cap + 1);
      const a = (topIdx / cap) * (Math.PI * 0.5);
      nr = Math.cos(a);
      ny = Math.sin(a);
      rad = radiusTop * nr;
      py = halfLen + radiusTop * ny;
    }
    for (let s = 0; s < cols; s++) {
      const th = (s / segs) * Math.PI * 2;
      const ct = Math.cos(th), st = Math.sin(th);
      const o = vi * 3;
      pos[o] = rad * ct; pos[o + 1] = py; pos[o + 2] = rad * st;
      nrm[o] = nr * ct; nrm[o + 1] = ny; nrm[o + 2] = nr * st;
      vi++;
    }
  }
  return buf;
}
