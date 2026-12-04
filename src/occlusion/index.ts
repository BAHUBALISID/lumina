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
    this.width = options.width;
    this.height = options.height;
    this.radius = options.radius ?? 4;
    const sigmaS = options.sigmaSpatial ?? 2.0;
    const sigmaC = options.sigmaColor ?? 0.06;
    const n = this.width * this.height;

    this.refinedDepth = new Float32Array(n);
    this.alphaMask = new Float32Array(n);
    this.tmp = new Float32Array(n);
    this.guide = new Float32Array(n * 3);
    this.sw = new Float32Array(this.radius * 2 + 1);

    const inv2S = 1 / (2 * sigmaS * sigmaS);
    for (let k = -this.radius; k <= this.radius; k++) {
      this.sw[k + this.radius] = Math.exp(-k * k * inv2S);
    }
    this.inv2C = 1 / (2 * sigmaC * sigmaC);
  }

  /** Run horizontal + vertical separable Joint Bilateral filtering (`this.refinedDepth`). Zero allocations. */
  refine(rgba: Uint8ClampedArray | Uint8Array, rawDepthMeters: Float32Array): Float32Array {
    const w = this.width;
    const h = this.height;
    const n = w * h;
    const guide = this.guide;
    const inv = 1 / 255;

    for (let i = 0; i < n; i++) {
      const i4 = i << 2;
      const i3 = i * 3;
      guide[i3] = rgba[i4] * inv;
      guide[i3 + 1] = rgba[i4 + 1] * inv;
      guide[i3 + 2] = rgba[i4 + 2] * inv;
    }

    runBilateral1D(rawDepthMeters, this.tmp, guide, this.sw, this.inv2C, w, h, this.radius, true);
    runBilateral1D(this.tmp, this.refinedDepth, guide, this.sw, this.inv2C, w, h, this.radius, false);
    return this.refinedDepth;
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
        if (d <= 0) continue;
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
