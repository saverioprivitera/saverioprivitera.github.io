/**
 * Procedural WebGL2 scroll film: the whole opening sequence (star, supernova, cosmic web,
 * gravity wells, stochastic trajectories, implied-volatility smile) drawn live in GLSL.
 * Exposes window.FilmGL.create(canvas) -> renderer or null when WebGL2 is unavailable.
 */
(() => {
  'use strict';
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const smoothstep = (e0, e1, x) => {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
};
const lerp = (a, b, t) => a + (b - a) * t;

// Deterministic PRNG so particles and stochastic paths are stable across loads
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ============================================================================
// Minimal 4x4 Matrix Math (Column-Major for WebGL)
// ============================================================================

function mat4Perspective(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1.0 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len; zy /= len; zz /= len;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1;
  xx /= len; xy /= len; xz /= len;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  const out = new Float32Array(16);
  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

function mat4Mul(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

function projectPoint(vp, x, y, z) {
  const cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12];
  const cy = vp[1] * x + vp[5] * y + vp[9] * z + vp[13];
  const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
  if (Math.abs(cw) < 1e-6) return { x: 0.5, y: 0.5, visible: false };
  return {
    x: (cx / cw) * 0.5 + 0.5,
    y: 0.5 - (cy / cw) * 0.5,
    visible: cw > 0,
  };
}

// ============================================================================
// GLSL Shaders (WebGL2 / GLSL ES 3.00)
// ============================================================================

const FULLSCREEN_VS = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 pos = vec2(
    (gl_VertexID == 1) ? 3.0 : -1.0,
    (gl_VertexID == 2) ? 3.0 : -1.0
  );
  vUv = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 0.0, 1.0);
}
`;

// Pass 1: Procedural Space / Singularity Star / Supernova / Horizon Warp Backdrop
const NOISE_GLSL = `
float hash21(vec2 p) {
  // Integer lattice keys keep shared corners identical across adjacent cells.
  uvec2 cell = uvec2(ivec2(p));
  uint h = cell.x * 1597334677u + cell.y * 3812015801u + 7919u;
  h = (h ^ (h >> 16u)) * 2246822519u;
  h = (h ^ (h >> 13u)) * 3266489917u;
  return float(h ^ (h >> 16u)) / 4294967296.0;
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
  float v = 0.0;
  float amp = 0.52;
  mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  for (int i = 0; i < 5; i++) {
    v += amp * noise(p);
    p = rot * p * 2.03 + vec2(17.1, 31.7);
    amp *= 0.5;
  }
  return v;
}
// Same field with fewer octaves, for broad shapes where the finest detail is never visible
float fbmN(vec2 p, int n) {
  float v = 0.0;
  float amp = 0.52;
  mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  for (int i = 0; i < 5; i++) {
    if (i >= n) break;
    v += amp * noise(p);
    p = rot * p * 2.03 + vec2(17.1, 31.7);
    amp *= 0.5;
  }
  return v;
}
`;

const BACKDROP_FS = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform vec2 uRes;
uniform float uP;
uniform float uTime;
uniform highp sampler3D uGas;

${NOISE_GLSL}

// Seamless radial FBM using unit direction vector (no atan -pi/+pi seam!)
float radialFbm(vec2 dir, float radCoord, float freq) {
  vec2 q1 = dir * freq + dir * radCoord;
  vec2 q2 = vec2(-dir.y, dir.x) * (freq * 1.35) + dir * (radCoord * 1.45) + vec2(9.2, 4.7);
  return 0.58 * fbm(q1) + 0.42 * fbm(q2);
}

// Integrate emissive gas at successive depths along the viewing ray.
vec3 nebula(vec2 q, float age, float time) {
  float d = length(q);
  if (d > 1.55) return vec3(0.0);
  vec3 emission = vec3(0.0);
  for (int i = 0; i < 8; ++i) {
    float z = (float(i) - 3.5) * 0.235;
    vec3 pos = vec3(q * (1.0 + z * 0.12), z);
    vec3 uv = pos * 0.075 + vec3(0.12, 0.27, 0.41 + time * 0.0007);
    vec3 flow = textureLod(uGas, uv, 0.0).rgb - 0.5;
    vec3 curl = textureLod(uGas, uv.yzx * 2.91 + flow * 0.057, 0.0).rgb - 0.5;
    vec3 gas = pos + flow * 0.24 + curl * 0.11;
    vec3 fine = textureLod(uGas, gas * 0.55 + age * 0.035, 0.0).rgb - 0.5;
    float grain = textureLod(uGas, gas * 1.87 + fine * 0.09, 0.0).r - 0.5;
    float dist = length(gas) + 0.085 * fine.x + 0.041 * grain;
    float shell = exp(-abs(dist - 0.96) * 16.0);
    float mist = exp(-abs(dist - 0.63) * 5.0);
    float folds = abs(curl.y + fine.y * 0.68 + grain * 0.3);
    float threads = exp(-folds * 24.0);
    float clumps = max(0.0, 0.43 + flow.x + curl.z + fine.z * 0.7);
    float density = (shell + 0.26 * mist) * (0.03 + threads + clumps * clumps);
    vec3 color = mix(vec3(0.36, 0.18, 0.59), vec3(0.28, 0.83, 1.0),
                     smoothstep(-0.3, 0.28, flow.y + 0.16 - (dist - 0.92)));
    emission += density * (color + 0.45 * density);
  }
  return emission * 0.115;
}

void main() {
  float aspect = uRes.x / max(uRes.y, 1.0);
  vec2 pCoord = (vUv - 0.5) * vec2(aspect, 1.0);
  float r = length(pCoord);
  vec2 dir = pCoord / max(r, 1e-4);
  float t = uTime;

  vec3 col = vec3(0.0006, 0.0008, 0.0012);

  // Phase weights
  float wStar = 1.0 - smoothstep(0.047, 0.078, uP);
  float wCorona = smoothstep(0.043, 0.075, uP) * (1.0 - smoothstep(0.08, 0.13, uP));
  float wSupernova = smoothstep(0.052, 0.078, uP) * (1.0 - smoothstep(0.202, 0.233, uP));
  float wHorizon = smoothstep(0.201, 0.235, uP) * (1.0 - smoothstep(0.62, 0.72, uP));

  // -------------------------------------------------------------------------
  // PHASE 1A: Singularity Star + Crisp 4-Point Crosshairs + Eclipse Ring
  // -------------------------------------------------------------------------
  if (wStar > 0.001) {
    float spikeRetract = 1.0 - smoothstep(0.04, 0.071, uP);
    float ringCollapse = smoothstep(0.026, 0.064, uP);

    // Compact hot star core
    float coreRad = mix(0.014, 0.055, ringCollapse);
    float core = exp(-r * r / (coreRad * coreRad * 0.48)) * 1.95;
    float innerHalo = exp(-r / mix(0.042, 0.11, ringCollapse)) * 0.62;

    // Razor-thin diffraction crosshairs (vertical + horizontal)
    float pulse = 0.5 + 0.5 * sin(t * 2.1 + 0.37 * sin(t * 1.15));
    float angle = 0.095 * sin(t * 0.88) + 0.03 * sin(t * 1.77);
    vec2 flare = mat2(cos(angle), sin(angle), -sin(angle), cos(angle)) * pCoord;
    vec2 beam = abs(flare);
    float vSpike = exp(-beam.x * 355.0 - beam.y * (4.8 + 4.0 * pulse));
    float hSpike = exp(-beam.y * 355.0 - beam.x * (8.5 - 4.7 * pulse));
    float soft = exp(-beam.x * 75.0 - beam.y * 8.0) + exp(-beam.y * 75.0 - beam.x * 8.0);
    float glint = exp(-abs(beam.x - 0.26 * fract(t * 0.47)) * 55.0 - beam.y * 240.0);
    float spikes = (vSpike + hSpike + 0.21 * soft + 0.46 * glint) * spikeRetract * (0.46 + 0.4 * pulse);

    // Flowing plasma carried around the eclipse rim.
    float ringR = mix(0.090, 0.052, ringCollapse) + 0.003 * pulse;
    vec2 flowDir = mat2(cos(t * 0.18), sin(t * 0.18), -sin(t * 0.18), cos(t * 0.18)) * dir;
    float wisps = radialFbm(flowDir, r * 14.0 - t * 0.52, 5.8);
    float ringDist = abs(r - ringR - 0.022 * (wisps - 0.5));
    float ringGlow = exp(-ringDist * ringDist / 0.00014) * (0.04 + 0.30 * wisps);
    float outerAura = exp(-max(r - ringR, 0.0) * 14.5) * smoothstep(ringR * 0.72, ringR * 1.04, r) * (0.035 + 0.92 * wisps * wisps);

    // Dark eclipse trough between core and halo ring at p ~ 0
    float eclipseDist = (r - 0.066) / 0.022;
    float eclipseDip = 1.0 - (1.0 - ringCollapse) * 0.55 * exp(-eclipseDist * eclipseDist);

    vec3 starCol = vec3(0.80, 0.96, 1.0) * core
                 + vec3(0.36, 0.76, 0.94) * innerHalo * eclipseDip
                 + vec3(0.62, 0.89, 1.0) * spikes
                 + mix(vec3(0.46, 0.42, 0.80), vec3(0.54, 0.84, 0.98), wisps) * (ringGlow + outerAura) * (1.0 - ringCollapse * 0.75);

    col += starCol * wStar;
  }

  // -------------------------------------------------------------------------
  // PHASE 1B: Swelling Radiant Plasma Sphere with Seamless Spiky Corona
  // -------------------------------------------------------------------------
  if (wCorona > 0.001) {
    float swell = smoothstep(0.049, 0.079, uP);
    float sphereR = mix(0.070, 0.185, swell);
    float rayCoarse = radialFbm(dir, r * 4.2 - uP * 14.0 - t * 0.12, 8.0);
    float rayFine = radialFbm(dir, r * 6.5 - uP * 20.0, 18.0);
    float spikesRad = mix(rayCoarse, rayFine, 0.52);

    float edge = 1.0 - smoothstep(sphereR * 0.16, sphereR * (0.76 + 0.52 * spikesRad), r);
    float hotCore = exp(-r * r / (sphereR * sphereR * 0.24)) * 1.85;
    float coronaRays = exp(-max(r - sphereR * 0.48, 0.0) * 14.5) * pow(spikesRad, 1.55) * 1.15;

    vec3 coronaCol = vec3(0.92, 0.98, 1.0) * hotCore
                   + vec3(0.46, 0.80, 0.98) * (edge * 0.82 + coronaRays);

    col += coronaCol * wCorona;
  }

  // -------------------------------------------------------------------------
  // PHASE 2: The outer shock passes the camera ahead of the inner ejecta.
  // -------------------------------------------------------------------------
  float flight = smoothstep(0.196, 0.254, uP);
  vec2 origin = pCoord + vec2(0.0, flight * 0.045);
  float distanceToCore = length(origin);
  vec2 ray = origin / max(distanceToCore, 0.0001);
  if (wSupernova > 0.001) {
    float age = clamp((uP - 0.055) / 0.16, 0.0, 1.0);
    float fit = min(1.0, aspect * 1.1);
    float radius = (0.12 + 0.31 * age + 0.49 * flight) * fit;
    float d = distanceToCore / radius;
    float flash = 1.0 - smoothstep(0.075, 0.148, uP);
    float wind = radialFbm(ray, d * 7.0 - age * 6.0, 61.0) - 0.5;
    vec3 ejecta = nebula(origin / radius - ray * wind * 0.095, age, t);
    float core = exp(-d * 8.0) * 2.2 + exp(-d * d * 1.95) * flash;
    float sparks = pow(max(0.0, wind + 0.18), 3.0) * exp(-abs(d - 0.88) * 6.0);
    float shellLight = 0.82 + smoothstep(0.65, 0.95, d) * 0.52;
    col += wSupernova * (ejecta * (shellLight + flash + wind * 1.3)
                         + vec3(0.58, 0.87, 1.0) * (core + sparks * 0.86));

    float shock = 1.0 - smoothstep(0.118, 0.19, uP);
    if (shock > 0.001) {
      float front = 0.10 + 1.15 * smoothstep(0.035, 0.177, uP);
      vec2 uv = pCoord / front;
      vec3 cloud = nebula(vec2(-uv.y, uv.x), age, t + 172.0);
      float cavity = smoothstep(0.27, 0.82, length(uv));
      col += cloud * wSupernova * shock * cavity * (0.83 + 0.92 * flash + wind);
    }
  }

  // Perspective trails pass the viewer while the distant horizon comes into focus.
  float rush = smoothstep(0.175, 0.231, uP) * (1.0 - smoothstep(0.249, 0.297, uP));
  if (rush > 0.001) {
    float travel = (uP - 0.19) * 55.0 + t * 0.12;
    float depth = log(distanceToCore + 0.05) * 3.8 - travel;
    vec3 drift = textureLod(uGas, vec3(ray * 0.17, depth * 0.039), 0.0).xyz - 0.5;
    vec2 path = ray + vec2(-ray.y, ray.x) * drift.x * 0.04;
    float wisps = radialFbm(path, depth, 39.0);
    float strands = radialFbm(path, depth * 2.7, 147.0);
    float streaks = pow(max(0.0, strands * 1.25 + wisps + drift.y * 0.46 - 0.94), 3.0);
    float reach = 1.0 - smoothstep(0.19 + flight * 0.34, 0.51 + flight * 0.65, distanceToCore);
    float sky = smoothstep(-0.035, 0.035, origin.y);
    float above = 1.0 - smoothstep(0.232, 0.259, uP);
    float below = (1.0 - smoothstep(0.207, 0.244, uP)) * exp(-distanceToCore * 4.2)
                  + smoothstep(0.248, 0.269, uP);
    float beams = mix(below, above, sky) * reach * (0.65 + 0.7 * drift.z);
    float plume = exp(-abs(origin.y) * 14.0) * exp(-distanceToCore * 4.8);
    col += vec3(0.42, 0.76, 1.0) * rush * (beams * (streaks * 1.75 + 0.004) + plume * 0.86 * wisps);
  }

  float yH = -0.045;

  // -------------------------------------------------------------------------
  // LUMINOUS HORIZON BAND (tight & crisp in Warp/Shift, cleanly gone in Pivot)
  // -------------------------------------------------------------------------
  if (wHorizon > 0.001) {
    float horizonIntensity = mix(1.05, 0.16, smoothstep(0.32, 0.48, uP))
                           * (1.0 - smoothstep(0.56, 0.68, uP));
    float dH = abs(pCoord.y - yH);
    float crispBand = exp(-dH * mix(180.0, 90.0, smoothstep(0.30, 0.50, uP)));
    float skyGlow = exp(-max(pCoord.y - yH, 0.0) * 24.0) * smoothstep(-0.03, 0.01, pCoord.y - yH) * 0.09;
    float centerBoost = 0.45 + 0.72 * exp(-pCoord.x * pCoord.x * 2.5);
    vec3 hCol = mix(vec3(0.48, 0.82, 0.98), vec3(0.94, 0.99, 1.0), crispBand);
    float spread = 1.0 - smoothstep(0.0, 0.31, abs(pCoord.x) - flight * flight * max(0.82, aspect * 0.5));
    col += hCol * (crispBand * 1.05 + skyGlow) * centerBoost * horizonIntensity * wHorizon * spread;
  }

  fragColor = vec4(col, 1.0);
}
`;

// Pass 2A: 3D Procedural Wireframe & Surface Mesh Shader
const LINE3D_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aColor;

uniform mat4 uViewProj;

out vec4 vColor;
out vec3 vWorldPos;

void main() {
  vWorldPos = aPos;
  vColor = aColor;
  gl_Position = uViewProj * vec4(aPos, 1.0);
}
`;

const LINE3D_FS = `#version 300 es
precision highp float;
in vec4 vColor;
in vec3 vWorldPos;
out vec4 fragColor;

uniform float uAlpha;
uniform float uFogDensity;

void main() {
  float dist = length(vWorldPos.xz);
  float fog = exp(-dist * dist * uFogDensity);
  float a = vColor.a * uAlpha * fog;
  if (a < 0.002) discard;
  fragColor = vec4(vColor.rgb * a, a);
}
`;

// Sample the same sheet from horizon to foreground. Each row is a triangle strip.
const WEB_VS = `#version 300 es
precision highp float;
uniform float uP;
uniform float uAspect;
uniform vec4 uWells[7];
out vec2 vWorld;
out float vDepression;
out float vRim;
out float vWeave;
out float vDepth;

void main() {
  float x = float(gl_VertexID / 2) / 128.0 - 1.0;
  float row = float(240 - gl_InstanceID - gl_VertexID % 2) / 240.0;
  float approach = smoothstep(0.39, 0.62, uP);
  float camera = mix(22.0, 14.2, approach);
  float depth = 2.3 / (row * 0.55 + 0.032);
  vWorld = vec2(x * max(uAspect, 1.48) * depth * 0.5, camera - depth);
  vDepth = row * 0.55;
  vDepression = 0.0;
  vRim = 0.0;
  vWeave = 0.0;
  for (int i = 0; i < 7; ++i) {
    vec4 well = uWells[i];
    float start = i == 0 ? 0.386 : (i <= 2 ? 0.443 : 0.467);
    float open = smoothstep(start, start + 0.095, uP);
    float dist = length(vWorld - well.xy);
    float radius = well.w * (0.18 + 1.14 * open);
    float r = dist / radius;
    float pit = exp(-r * r * r * r * 1.6);
    vDepression += well.z * open * pit;
    vRim += open * exp(-abs(r - 1.08) * 18.0);
    float front = (uP - start) * (i == 0 ? 118.0 : 95.0);
    vWeave = max(vWeave, smoothstep(0.0, 2.6, front - dist));
  }
  float drop = vDepression * 0.68 - vRim * 0.035;
  float y = -0.045 - vDepth - drop / depth;
  gl_Position = vec4(x * depth, 2.0 * y * depth, depth - 2.0, depth);
}
`;

const WEB_FS = `#version 300 es
precision highp float;
uniform float uP;
uniform float uAspect;
uniform float uTime;
in vec2 vWorld;
in float vDepression;
in float vRim;
in float vWeave;
in float vDepth;
out vec4 fragColor;
${NOISE_GLSL}

void main() {
  // Irregular gas filaments straighten onto the same lattice as the front passes.
  float lock = vWeave;
  float age = min(uP, 0.395);
  vec2 plane = vWorld * vec2(0.125, -0.115);
  plane.y += 2.53 - age * 12.0 - 0.012 * sin(uTime * 0.3);
  float drift = fbmN(plane * 2.5, 3);
  float web = fbmN(plane * 6.0 + vec2(drift, -drift) * 2.4, 4);
  vec2 grid = vWorld / vec2(uAspect < 0.8 ? 0.42 : 0.27, 0.30)
            + (vec2(drift, web) - 0.5) * (1.0 - lock) * 2.3;
  vec2 width = max(fwidth(grid), vec2(0.0001));
  vec2 delta = abs(fract(grid + 0.5) - 0.5);
  vec2 wire = (1.0 - smoothstep(vec2(0.0), width * 0.96, delta))
            * (1.0 - smoothstep(vec2(0.28), vec2(0.95), width));
  float line = max(wire.x, wire.y);
  float cell = min(delta.x, delta.y);
  float ridge = exp(-abs(web - 0.51) * 23.0);
  float fog = exp(-vDepth * 16.0);
  float wells = exp(-vDepression * 1.35);
  float gas = mix(1.0, 0.12, lock) * wells;
  vec3 ice = vec3(0.35, 0.73, 0.93);
  vec3 field = ice * (0.012 + ridge * 0.17 + 0.24 * fog) * gas;

  for (int i = 0; i < 2; i++) {
    vec2 stars = plane * (i == 0 ? 52.0 : 107.0);
    vec2 id = floor(stars);
    vec2 offset = vec2(hash21(id), hash21(id + 17.0));
    vec2 diff = fract(stars) - 0.18 - 0.64 * offset;
    float spark = hash21(id - 30.0);
    float star = exp(-dot(diff, diff) / (0.003 + 0.012 * spark));
    float cluster = smoothstep(0.31, 0.73, web) + ridge;
    vec3 hue = mix(vec3(0.47, 0.83, 1.0), vec3(1.0, 0.45, 0.14),
                   smoothstep(0.65, 0.81, drift + 0.13 * spark));
    float gather = mix(1.0, 0.08 + 4.0 * exp(-cell * 15.0), lock);
    field += hue * cluster * star * spark * spark * 2.6 * smoothstep(0.02, 0.16, vDepth)
           * gather * (0.23 + 0.77 * gas) * wells;
  }

  float glow = vRim * (0.5 + 0.7 * ridge);
  field += vec3(0.57, 0.78, 1.0) * (line * lock * (0.038 + 0.11 * wells) + glow * 0.22);
  field += ice * ridge * lock * wells * exp(-cell * 16.0) * 0.22;
  float visible = smoothstep(0.245, 0.29, uP) * (1.0 - smoothstep(0.84, 0.91, uP));
  fragColor = vec4(field * visible, 1.0);
}
`;

// Pass 2B: Animated Stochastic Filament Ribbons (Phase 5)
const FILAMENT_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 2) in vec2 aMeta; // x = path t [0..1], y = path seed

uniform mat4 uViewProj;
uniform float uTime;
uniform float uP;

out vec4 vColor;
out vec3 vWorldPos;
out float vPulse;

void main() {
  vec3 pos = aPos;
  float phase = aMeta.x * 7.5 - uTime * 0.9 - uP * 14.0 + aMeta.y * 6.2831;
  pos.y += sin(phase) * 0.18 + cos(phase * 0.55 + aMeta.y * 12.0) * 0.10;
  pos.x += cos(phase * 0.4 + aMeta.y * 5.0) * 0.08;

  // Travelling luminous pulse along each trajectory
  float pulsePos = fract(uTime * 0.14 + aMeta.y + uP * 1.4);
  float dp = abs(aMeta.x - pulsePos);
  vPulse = 0.68 + 0.85 * exp(-dp * dp * 38.0);

  // Fade out tips smoothly
  float tipFade = smoothstep(0.0, 0.12, aMeta.x) * smoothstep(1.0, 0.88, aMeta.x);
  vColor = vec4(aColor.rgb, aColor.a * tipFade);
  vWorldPos = pos;
  gl_Position = uViewProj * vec4(pos, 1.0);
}
`;

const FILAMENT_FS = `#version 300 es
precision highp float;
in vec4 vColor;
in vec3 vWorldPos;
in float vPulse;
out vec4 fragColor;

uniform float uAlpha;

void main() {
  float dist = length(vWorldPos.xz);
  float fog = exp(-dist * dist * 0.0026);
  float a = vColor.a * uAlpha * fog;
  if (a < 0.002) discard;
  fragColor = vec4(vColor.rgb * vPulse * a, a);
}
`;

// Pass 3: Bloom Threshold Extract & Separable 9-tap Gaussian Blur
const BLOOM_EXTRACT_FS = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uTex;
uniform float uThreshold;

void main() {
  vec3 c = texture(uTex, vUv).rgb;
  float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
  float knee = 0.25;
  float soft = clamp((luma - uThreshold + knee) / (2.0 * knee), 0.0, 1.0);
  soft = soft * soft;
  float contrib = max(luma - uThreshold, soft * knee) / max(luma, 1e-4);
  fragColor = vec4(c * max(contrib, 0.0), 1.0);
}
`;

const BLUR_FS = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uTex;
uniform vec2 uDir;

void main() {
  vec3 sum = texture(uTex, vUv).rgb * 0.227027;
  sum += texture(uTex, vUv + uDir * 1.384615).rgb * 0.316216;
  sum += texture(uTex, vUv - uDir * 1.384615).rgb * 0.316216;
  sum += texture(uTex, vUv + uDir * 3.230769).rgb * 0.070270;
  sum += texture(uTex, vUv - uDir * 3.230769).rgb * 0.070270;
  fragColor = vec4(sum, 1.0);
}
`;

// Pass 4: Final Composite (Scene + Tight Bloom + Wide Bloom + ACES Filmic Tone Mapping)
// Glowing amber points at the bottom of each gravity well (screen-space sprites)
const DOT_VS = `#version 300 es
layout(location = 0) in vec4 aDot;   // ndc x, ndc y, size in px, intensity
out float vI;
void main() { gl_Position = vec4(aDot.xy, 0.0, 1.0); gl_PointSize = aDot.z; vI = aDot.w; }
`;
const DOT_FS = `#version 300 es
precision highp float;
in float vI;
out vec4 fragColor;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  float d = dot(q, q);
  if (d > 1.0) discard;
  float g = exp(-d * 26.0) * 3.2 + exp(-d * 6.0) * 0.32;
  vec3 c = mix(vec3(1.0, 0.52, 0.16), vec3(1.0, 0.88, 0.66), exp(-d * 60.0));
  fragColor = vec4(c * g * vI, 0.0);
}
`;

// Upsamples the soft, expensive backdrop (rendered at reduced resolution) into the scene
const COPY_FS = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uTex;
uniform float uKeepAlpha;
void main() { vec4 c = texture(uTex, vUv); fragColor = vec4(c.rgb, mix(1.0, clamp(c.a, 0.0, 1.0), uKeepAlpha)); }
`;

const COMPOSITE_FS = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uScene;
uniform sampler2D uBloomTight;
uniform sampler2D uBloomWide;
uniform float uBloomStrength;

vec3 acesToneMap(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
  vec3 base = texture(uScene, vUv).rgb;
  vec3 tight = texture(uBloomTight, vUv).rgb;
  vec3 wide = texture(uBloomWide, vUv).rgb;

  vec3 hdr = base + (tight * 0.72 + wide * 0.58) * uBloomStrength;
  vec3 mapped = acesToneMap(hdr * 1.08);
  mapped = pow(mapped, vec3(1.0 / 2.15));
  fragColor = vec4(mapped, 1.0);
}
`;

// ============================================================================
// WebGL Helpers
// ============================================================================

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(sh);
    gl.deleteShader(sh);
    throw new Error(`Shader compile error: ${info}`);
  }
  return sh;
}

function createProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`Program link error: ${info}`);
  }
  return prog;
}

function createFBO(gl, width, height, useFloat, withDepth) {
  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);

  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

  const internalFormat = useFloat ? gl.RGBA16F : gl.RGBA8;
  const type = useFloat ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, width, height, 0, gl.RGBA, type, null);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);

  let depthRb = null;
  if (withDepth) {
    depthRb = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, depthRb);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, width, height);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRb);
  }

  const complete = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return { fbo, tex, depthRb, width, height, complete };
}

function deleteFBO(gl, target) {
  if (!target) return;
  if (target.tex) gl.deleteTexture(target.tex);
  if (target.depthRb) gl.deleteRenderbuffer(target.depthRb);
  if (target.fbo) gl.deleteFramebuffer(target.fbo);
}

function buildMeshVAO(gl, positions, colors, metas = null) {
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);

  const posBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(positions), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

  const colBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(colors), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);

  if (metas) {
    const metaBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, metaBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(metas), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);
  }

  gl.bindVertexArray(null);
  return { vao, count: positions.length / 3 };
}

// ============================================================================
// Procedural 3D Geometry Builders (Phases 4, 5, 6)
// ============================================================================

// Shared well positions and dimensions for the cosmic sheet and trajectories.
const WELLS = [
  { x: 0.0, z: 3.8, d: 3.35, s: 2.35 },   // Foreground center basin
  { x: -7.8, z: 1.5, d: 2.65, s: 2.4 },   // Mid-left
  { x: 8.1, z: 1.2, d: 2.55, s: 2.3 },    // Mid-right
  { x: -1.4, z: -5.8, d: 2.8, s: 2.6 },   // Center-far
  { x: -10.8, z: -8.2, d: 2.2, s: 2.7 },  // Far-left
  { x: 9.6, z: -8.6, d: 2.35, s: 2.6 },   // Far-right
  { x: 3.4, z: -14.0, d: 2.0, s: 3.0 },   // Distant horizon basin
];

function multiWellHeight(x, z) {
  let y = 0.0;
  for (let i = 0; i < WELLS.length; i++) {
    const w = WELLS[i];
    const dx = x - w.x;
    const dz = z - w.z;
    const r2 = (dx * dx + dz * dz) / (2.0 * w.s * w.s);
    y -= w.d * Math.exp(-r2);
  }
  y += 0.14 * Math.sin(x * 0.35) * Math.cos(z * 0.35);
  return y;
}

// Phase 5B: 48 3D Stochastic Wave Trajectories (Cyan & Amber Filaments)
function buildStochasticFilaments(gl) {
  const rand = mulberry32(918273);
  const pos = [];
  const col = [];
  const meta = [];

  const pathCount = 46;
  const segs = 110;
  const draws = [];

  for (let k = 0; k < pathCount; k++) {
    const startVertex = pos.length / 3;
    const isAmber = k % 3 === 0;
    const zBase = lerp(-15.0, 9.5, k / (pathCount - 1)) + (rand() - 0.5) * 1.4;
    const xSpan = 21.0 + rand() * 8.0;
    const freq1 = 0.22 + rand() * 0.24;
    const freq2 = 0.48 + rand() * 0.35;
    const phase1 = rand() * Math.PI * 2;
    const phase2 = rand() * Math.PI * 2;
    const amp1 = 0.45 + rand() * 0.95;
    const amp2 = 0.20 + rand() * 0.45;
    const lift = 0.18 + rand() * 0.85;
    const zCurve = (rand() - 0.5) * 4.2;
    const seed = rand();

    const baseCol = isAmber
      ? [1.0, 0.72, 0.38]
      : [0.74, 0.95, 1.0];

    for (let s = 0; s <= segs; s++) {
      const t = s / segs;
      const x = lerp(-xSpan, xSpan, t);
      const z = zBase + Math.sin(t * Math.PI * 2 + phase1) * zCurve;
      const terrainY = multiWellHeight(x, z);
      const wave =
        Math.sin(x * freq1 + phase1) * amp1 +
        Math.cos(x * freq2 + phase2) * amp2;
      const y = Math.max(terrainY + 0.15, terrainY * 0.45 + lift + wave);

      pos.push(x, y, z);
      col.push(baseCol[0], baseCol[1], baseCol[2], isAmber ? 0.88 : 0.78);
      meta.push(t, seed);
    }

    draws.push({ first: startVertex, count: segs + 1 });
  }

  return {
    mesh: buildMeshVAO(gl, pos, col, meta),
    draws,
  };
}

// Phase 6: 3D Implied Volatility Smile Surface + Vertical Axis Arrow
function volatilityY(u, v) {
  // u in [-1, 1] = log-moneyness/strike, v in [-1, 1] = maturity (-1 front/short, +1 back/long)
  const shortTermFactor = lerp(1.24, 0.62, (v + 1.0) * 0.5);
  // a rounder, deeper bowl: stronger convexity across strikes
  const smile = Math.pow(Math.abs(u), 2.0) * 2.75 * shortTermFactor;
  const skew = -0.14 * u * shortTermFactor;
  const termTilt = 0.49 * v;
  return -0.92 + smile + skew + termTilt;
}

function buildVolatilitySurface(gl) {
  const halfW = 5.4;
  const halfD = 3.1;
  const nu = 60;
  const nv = 30;

  const linePos = [];
  const lineCol = [];
  const fillPos = [];
  const fillCol = [];

  const pt = (iu, iv) => {
    const u = (iu / nu) * 2 - 1;
    const v = (iv / nv) * 2 - 1;
    // Slight wing flare toward front short-maturity edge (just like the reference)
    const flare = lerp(1.16, 0.86, (v + 1.0) * 0.5);
    const x = u * halfW * flare;
    const z = -v * halfD;
    const y = volatilityY(u, v);
    return { x, y, z, u, v };
  };

  const colorForUV = (u, v, isFrontEdge, isWingEdge) => {
    const edgeWarmth = Math.max(
      isFrontEdge ? 1.0 : Math.pow(clamp(1.0 - (v + 1.0) * 1.4, 0.0, 1.0), 2.0) * 0.5,
      isWingEdge ? 1.0 : Math.pow(clamp((Math.abs(u) - 0.78) / 0.22, 0.0, 1.0), 1.8) * 0.85
    );
    const r = lerp(0.62, 1.0, edgeWarmth);
    const g = lerp(0.89, 0.76, edgeWarmth);
    const b = lerp(0.99, 0.42, edgeWarmth);
    const a = isFrontEdge || isWingEdge ? 1.05 : 0.16;
    return [r, g, b, a];
  };

  // Wireframe lines along U (constant maturity slices)
  for (let iv = 0; iv <= nv; iv++) {
    const isFront = iv === 0;
    for (let iu = 0; iu < nu; iu++) {
      const a = pt(iu, iv);
      const b = pt(iu + 1, iv);
      const ca = colorForUV(a.u, a.v, isFront, false);
      const cb = colorForUV(b.u, b.v, isFront, false);
      linePos.push(a.x, a.y, a.z, b.x, b.y, b.z);
      lineCol.push(...ca, ...cb);
    }
  }

  // Wireframe lines along V (constant strike slices)
  for (let iu = 0; iu <= nu; iu++) {
    const isWing = iu === 0 || iu === nu;
    for (let iv = 0; iv < nv; iv++) {
      const a = pt(iu, iv);
      const b = pt(iu, iv + 1);
      const ca = colorForUV(a.u, a.v, false, isWing);
      const cb = colorForUV(b.u, b.v, false, isWing);
      linePos.push(a.x, a.y, a.z, b.x, b.y, b.z);
      lineCol.push(...ca, ...cb);
    }
  }

  // Subtle translucent dark-cyan surface fill (offset slightly below wireframe to eliminate Z-fighting)
  const fillYOffset = -0.028;
  for (let iv = 0; iv < nv; iv++) {
    for (let iu = 0; iu < nu; iu++) {
      const p00 = pt(iu, iv);
      const p10 = pt(iu + 1, iv);
      const p01 = pt(iu, iv + 1);
      const p11 = pt(iu + 1, iv + 1);
      const sh = (q) => {   // shaded per corner, so the fill blends smoothly instead of in flat tiles
        const gloss = Math.exp(-Math.pow((q.u - 0.35 * q.v) * 2.1, 2));
        const shade = 0.055 + 0.042 * gloss + 0.023 * q.v;
        return [shade * 0.52, shade * 0.92, shade * 1.24, 0.92];
      };
      const c00 = sh(p00), c10 = sh(p10), c01 = sh(p01), c11 = sh(p11);
      fillPos.push(
        p00.x, p00.y + fillYOffset, p00.z,
        p10.x, p10.y + fillYOffset, p10.z,
        p11.x, p11.y + fillYOffset, p11.z,
        p00.x, p00.y + fillYOffset, p00.z,
        p11.x, p11.y + fillYOffset, p11.z,
        p01.x, p01.y + fillYOffset, p01.z
      );
      fillCol.push(...c00, ...c10, ...c11, ...c00, ...c11, ...c01);
    }
  }

  // Luminous warm amber-gold front smile & wing rim ribbon (adds bold neon edge glow)
  const rimPos = [];
  const rimCol = [];
  const addRibbon = (pts, halfThick, colRgb, alongNormal) => {
    /* offset of each point: straight up, or perpendicular to the curve so the ribbon keeps the
       same thickness on the steep walls of the smile */
    const off = pts.map((q, i) => {
      if (!alongNormal) return [0, halfThick];
      const a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)];
      const tx = b.x - a.x, ty = b.y - a.y, l = Math.hypot(tx, ty) || 1;
      return [-ty / l * halfThick, tx / l * halfThick];
    });
    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i];
      const b = pts[i + 1];
      const oa = off[i], ob = off[i + 1];
      rimPos.push(
        a.x + oa[0], a.y + oa[1], a.z,
        b.x + ob[0], b.y + ob[1], b.z,
        b.x - ob[0], b.y - ob[1], b.z,
        a.x + oa[0], a.y + oa[1], a.z,
        b.x - ob[0], b.y - ob[1], b.z,
        a.x - oa[0], a.y - oa[1], a.z
      );
      for (let k = 0; k < 6; k++) rimCol.push(colRgb[0], colRgb[1], colRgb[2], 1.15);
    }
  };

  const frontCurve = [];
  for (let iu = 0; iu <= nu * 2; iu++) frontCurve.push(pt(iu / 2, 0));
  addRibbon(frontCurve, 0.022, [1.0, 0.68, 0.30], true);

  const leftWing = [];
  const rightWing = [];
  for (let iv = 0; iv <= nv; iv++) {
    leftWing.push(pt(0, iv));
    rightWing.push(pt(nu, iv));
  }
  addRibbon(leftWing, 0.018, [1.0, 0.66, 0.28]);
  addRibbon(rightWing, 0.018, [1.0, 0.66, 0.28]);

  // Crisp glowing white vertical axis arrow (2-triangle shaft quad + clean arrowhead)
  const yStart = volatilityY(0, 0) - 0.02;
  const yTip = 2.65;
  const hw = 0.018;
  const axisPos = [
    -hw, yStart, 0,
     hw, yStart, 0,
     hw, yTip - 0.14, 0,
    -hw, yStart, 0,
     hw, yTip - 0.14, 0,
    -hw, yTip - 0.14, 0,
  ];
  const axisCol = [
    0.76, 0.94, 1.0, 0.95,
    0.76, 0.94, 1.0, 0.95,
    1.0, 1.0, 1.0, 1.45,
    0.76, 0.94, 1.0, 0.95,
    1.0, 1.0, 1.0, 1.45,
    1.0, 1.0, 1.0, 1.45,
  ];

  // Arrowhead triangle
  const headPos = [
    0, yTip + 0.08, 0,
    -0.11, yTip - 0.18, 0,
    0.11, yTip - 0.18, 0,
  ];
  const headCol = [
    1.0, 1.0, 1.0, 1.45,
    0.88, 0.96, 1.0, 1.25,
    0.88, 0.96, 1.0, 1.25,
  ];

  return {
    wire: buildMeshVAO(gl, linePos, lineCol),
    fill: buildMeshVAO(gl, fillPos, fillCol),
    rim: buildMeshVAO(gl, rimPos, rimCol),
    axis: buildMeshVAO(gl, axisPos, axisCol),
    head: buildMeshVAO(gl, headPos, headCol),
    tipWorld: [0, yTip + 0.08, 0],
  };
}

// ============================================================================
// Renderer: draws one frame for scroll progress p in [0,1]; the page owns scroll,
// text beats and HUD. Returns the projected axis tip (fractions of the canvas).
// ============================================================================
/* where the bottom of a gravity well lands on screen: the same maths as WEB_VS, run for one point */
function wellOpen(i, p) {
  const start = i === 0 ? 0.386 : (i <= 2 ? 0.443 : 0.467);
  return [start, smoothstep(start, start + 0.095, p)];
}
function webProject(wx, wz, p, aspect, sink = 1) {
  const camera = lerp(22.0, 14.2, smoothstep(0.39, 0.62, p));
  const depth = camera - wz;
  if (depth < 3.95 || depth > 71.0) return null;
  const vDepth = 2.3 / depth - 0.032;
  let dep = 0, rim = 0;
  for (let i = 0; i < WELLS.length; i++) {
    const w = WELLS[i], open = wellOpen(i, p)[1];
    const r = Math.hypot(wx - w.x, wz - w.z) / (w.s * (0.18 + 1.14 * open));
    dep += w.d * open * Math.exp(-r * r * r * r * 1.6);
    rim += open * Math.exp(-Math.abs(r - 1.08) * 18.0);
  }
  const y = -0.045 - vDepth - sink * (dep * 0.68 - rim * 0.035) / depth;
  return { x: wx / (Math.max(aspect, 1.48) * depth * 0.5), y: 2.0 * y, depth };
}

function create(canvas) {
  let gl = null;
  try {
    gl = canvas.getContext('webgl2', { antialias: true, alpha: false, powerPreference: 'high-performance', preserveDrawingBuffer: false });
  } catch (e) { gl = null; }
  if (!gl) return null;
  try { return build(gl, canvas); } catch (e) { console.warn('FilmGL disabled:', e); return null; }
}

function build(gl, canvas) {
  const hasFloatFbo = Boolean(gl.getExtension('EXT_color_buffer_float'));
  const progBackdrop = createProgram(gl, FULLSCREEN_VS, BACKDROP_FS);
  const gasNoise = new Uint8Array(64 * 64 * 64 * 4);
  const gasRand = mulberry32(3917);
  for (let i = 0; i < gasNoise.length; i++) gasNoise[i] = gasRand() * 256;
  gl.activeTexture(gl.TEXTURE3);
  gl.bindTexture(gl.TEXTURE_3D, gl.createTexture());
  gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, 64, 64, 64, 0, gl.RGBA, gl.UNSIGNED_BYTE, gasNoise);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.useProgram(progBackdrop);
  gl.uniform1i(gl.getUniformLocation(progBackdrop, 'uGas'), 3);
  gl.activeTexture(gl.TEXTURE0);
  const progLine = createProgram(gl, LINE3D_VS, LINE3D_FS);
  const progWeb = createProgram(gl, WEB_VS, WEB_FS);
  gl.useProgram(progWeb);
  gl.uniform4fv(gl.getUniformLocation(progWeb, 'uWells[0]'), WELLS.flatMap(w => [w.x, w.z, w.d, w.s]));
  const progFilament = createProgram(gl, FILAMENT_VS, FILAMENT_FS);
  const progExtract = createProgram(gl, FULLSCREEN_VS, BLOOM_EXTRACT_FS);
  const progBlur = createProgram(gl, FULLSCREEN_VS, BLUR_FS);
  const progComposite = createProgram(gl, FULLSCREEN_VS, COMPOSITE_FS);
  const progCopy = createProgram(gl, FULLSCREEN_VS, COPY_FS);
  const progDot = createProgram(gl, DOT_VS, DOT_FS);
  const dotData = new Float32Array(WELLS.length * 4), dotVao = gl.createVertexArray(), dotBuf = gl.createBuffer();
  gl.bindVertexArray(dotVao); gl.bindBuffer(gl.ARRAY_BUFFER, dotBuf);
  gl.bufferData(gl.ARRAY_BUFFER, dotData.byteLength, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  const MAX_POINT = (gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE) || [1, 64])[1];
  const uCopy = gl.getUniformLocation(progCopy, 'uTex'), uKeep = gl.getUniformLocation(progCopy, 'uKeepAlpha');
  const emptyVao = gl.createVertexArray();
  const filaments = buildStochasticFilaments(gl);
  const volSurface = buildVolatilitySurface(gl);

  const U = (prog, names) => Object.fromEntries(names.map(n => [n, gl.getUniformLocation(prog, n)]));
  const uBackdrop = U(progBackdrop, ['uRes', 'uP', 'uTime']);
  const uLine = U(progLine, ['uViewProj', 'uAlpha', 'uFogDensity']);
  const uWeb = U(progWeb, ['uP', 'uTime', 'uAspect']);
  const uFil = U(progFilament, ['uViewProj', 'uTime', 'uP', 'uAlpha']);
  const uExtract = U(progExtract, ['uTex', 'uThreshold']);
  const uBlur = U(progBlur, ['uTex', 'uDir']);
  const uComp = U(progComposite, ['uScene', 'uBloomTight', 'uBloomWide', 'uBloomStrength']);

  let fboScene = null, fboTightA = null, fboTightB = null, fboWideA = null, fboWideB = null, fboBack = null, fboLines = null;
  let useHdrFloat = hasFloatFbo, vpWidth = 0, vpHeight = 0;
  /* the nebula, supernova and horizon glow are soft by nature: they render at 60% resolution,
     which cuts their cost by almost two thirds; wires and grids stay at full resolution */
  let backScale = 0.6;
  /* thin wires (trajectories, surface, axis) are drawn into their own 4x multisampled layer so
     they stay smooth; the grid already anti-aliases itself, so the big full-screen passes stay cheap */
  /* only on standard-density screens: at 2x the lines are already smooth, as in the original */
  const MAX_SAMPLES = Math.min(4, gl.getParameter(gl.MAX_SAMPLES) || 0);
  let SAMPLES = 0, ms = null;
  /* render at the screen's full density, up to 2x, like the original engine. Only a device that
     really cannot keep up (under ~20 fps for two seconds) steps down once, to 1.5x; a browser that
     caps animation at 30 fps (battery saver) is not mistaken for a slow one */
  const TOP = Math.min(window.devicePixelRatio || 1, 2);
  /* computers: never below the screen's real resolution (1 canvas pixel per CSS pixel), so the
     image is never enlarged and never looks grainy. Only the extra density of Retina/HiDPI screens
     is capped (2.4 million pixels, where the difference is hard to see), and if frames stay slower
     than ~48 fps the film gives back first that extra density, then some resolution of the soft
     backdrop (nebula, supernova, horizon glow), never the sharpness of grid, lines and surface. */
  const DESKTOP = !(window.matchMedia && matchMedia('(pointer: coarse)').matches);
  const STEP = 0.75, MIN_SCALE = Math.min(TOP, 1);
  let budget = DESKTOP ? 2.4e6 : Infinity, skip = 0, settled = false;
  let scale = TOP, frameN = 0, acc = 0, accN = 0, dropped = false;
  /* the final graph is the lightest part of the film: there it always renders at the screen's full
     density (up to 2x), with smoothed lines, so the thin wires never look grainy */
  let hi = false;

  function makeMS(w, h) {
    if (ms) { gl.deleteFramebuffer(ms.fbo); gl.deleteRenderbuffer(ms.color); gl.deleteRenderbuffer(ms.depth); ms = null; }
    if (SAMPLES < 2) return;
    const fbo = gl.createFramebuffer(), color = gl.createRenderbuffer(), depth = gl.createRenderbuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.bindRenderbuffer(gl.RENDERBUFFER, color);
    gl.renderbufferStorageMultisample(gl.RENDERBUFFER, SAMPLES, useHdrFloat ? gl.RGBA16F : gl.RGBA8, w, h);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, color);
    gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
    gl.renderbufferStorageMultisample(gl.RENDERBUFFER, SAMPLES, gl.DEPTH_COMPONENT16, w, h);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (ok) ms = { fbo, color, depth };
    else { gl.deleteFramebuffer(fbo); gl.deleteRenderbuffer(color); gl.deleteRenderbuffer(depth); }
  }

  function allocateFBOs(w, h) {
    [fboScene, fboTightA, fboTightB, fboWideA, fboWideB, fboBack, fboLines].forEach((f) => deleteFBO(gl, f));
    const tw = Math.max(1, Math.floor(w * 0.5)), th = Math.max(1, Math.floor(h * 0.5));
    const ww = Math.max(1, Math.floor(w * 0.25)), wh = Math.max(1, Math.floor(h * 0.25));
    fboScene = createFBO(gl, w, h, useHdrFloat, true);
    if (!fboScene.complete && useHdrFloat) {
      deleteFBO(gl, fboScene); useHdrFloat = false; fboScene = createFBO(gl, w, h, false, true);
    }
    fboTightA = createFBO(gl, tw, th, useHdrFloat, false);
    fboTightB = createFBO(gl, tw, th, useHdrFloat, false);
    fboWideA = createFBO(gl, ww, wh, useHdrFloat, false);
    fboWideB = createFBO(gl, ww, wh, useHdrFloat, false);
    fboBack = createFBO(gl, Math.max(1, Math.round(w * backScale)), Math.max(1, Math.round(h * backScale)), useHdrFloat, false);
    fboLines = createFBO(gl, w, h, useHdrFloat, false);
    SAMPLES = w * h < 9.5e6 && (hi ? TOP : scale) < 1.99 ? MAX_SAMPLES : 0;   // smooth the wires below 2x
    makeMS(w, h);
  }
  function resize(force) {
    const rect = canvas.getBoundingClientRect();
    if (DESKTOP) scale = Math.max(MIN_SCALE, Math.min(TOP, Math.sqrt(budget / Math.max(1, rect.width * rect.height))));
    const use = hi ? TOP : scale;
    const w = Math.max(1, Math.round(rect.width * use));
    const h = Math.max(1, Math.round(rect.height * use));
    if (w !== vpWidth || h !== vpHeight || force) {
      vpWidth = w; vpHeight = h; canvas.width = w; canvas.height = h; allocateFBOs(w, h);
    }
  }
  function adapt(dt, p) {
    if (hi) { acc = 0; accN = 0; return; }                        // the final graph is light: no need
    if (++frameN < 60 || document.hidden || dt > 0.09) return;   // skip start-up and tab switches
    if (skip > 0) { skip--; return; }                              // let a new size settle first
    if (DESKTOP) {
      if (settled) return;
      acc += dt; accN++;
      if (accN < 60) return;
      const avg = acc / accN; acc = 0; accN = 0;
      if (avg <= 0.021) return;
      skip = 20;
      if (scale > MIN_SCALE + 0.01) { budget *= STEP; resize(); }          // give back HiDPI density
      else if (backScale > 0.46) { backScale = 0.45; resize(true); }      // soften the soft backdrop a bit
      else settled = true;
      return;
    }
    if (dropped) return;
    acc += dt; accN++;
    if (accN < 120) return;
    const avg = acc / accN; acc = 0; accN = 0;
    if (avg > 0.05 && scale > 1.5) { scale = 1.5; dropped = true; resize(); }
  }

  function runBlurPass(srcFbo, dstA, dstB, spread) {
    gl.useProgram(progBlur); gl.bindVertexArray(emptyVao);
    gl.activeTexture(gl.TEXTURE0); gl.uniform1i(uBlur.uTex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, dstA.fbo); gl.viewport(0, 0, dstA.width, dstA.height);
    gl.bindTexture(gl.TEXTURE_2D, srcFbo.tex); gl.uniform2f(uBlur.uDir, spread / dstA.width, 0.0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.FRAMEBUFFER, dstB.fbo); gl.viewport(0, 0, dstB.width, dstB.height);
    gl.bindTexture(gl.TEXTURE_2D, dstA.tex); gl.uniform2f(uBlur.uDir, 0.0, spread / dstB.height);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  function render(p, t, dt) {
    hi = p > 0.87 || (hi && p > 0.85);
    if (dt) adapt(dt, p);
    resize();
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fboBack.fbo);
    gl.viewport(0, 0, fboBack.width, fboBack.height);
    gl.useProgram(progBackdrop); gl.bindVertexArray(emptyVao);
    gl.uniform2f(uBackdrop.uRes, fboBack.width, fboBack.height);
    gl.uniform1f(uBackdrop.uP, p); gl.uniform1f(uBackdrop.uTime, t);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.bindFramebuffer(gl.FRAMEBUFFER, fboScene.fbo);
    gl.viewport(0, 0, vpWidth, vpHeight);
    gl.clearColor(0.004, 0.002, 0.008, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(progCopy);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, fboBack.tex); gl.uniform1i(uCopy, 0); gl.uniform1f(uKeep, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    const aspect = vpWidth / Math.max(vpHeight, 1);
    const proj = mat4Perspective((44 * Math.PI) / 180, aspect, 0.1, 140.0);
    const toPivot = smoothstep(0.56, 0.68, p);
    const toSurface = smoothstep(0.84, 0.94, p);
    const swayX = Math.sin(t * 0.28) * 0.28 * (1 - smoothstep(0.69, 0.79, p));
    const swayY = Math.cos(t * 0.22) * 0.10;
    const camX = swayX;
    let camY = lerp(3.45, 2.95, toPivot), camZ = lerp(16.2, 15.8, toPivot);
    let lookY = lerp(-0.55, 2.55, toPivot), lookZ = lerp(0.0, -2.2, toPivot);
    camY = lerp(camY, 3.65, toSurface) + swayY;
    camZ = lerp(camZ, 14.5, toSurface);
    lookY = lerp(lookY, 1.05, toSurface);
    lookZ = lerp(lookZ, 0.0, toSurface);
    const view = mat4LookAt([camX, camY, camZ], [0, lookY, lookZ], [0, 1, 0]);
    const viewProj = mat4Mul(proj, view);
    /* the closing surface sits low in the frame, leaving the sky above for the last text */
    const lower = DROP * smoothstep(0.84, 0.95, p);
    for (let i = 0; i < 4; i++) viewProj[1 + i * 4] -= lower * viewProj[3 + i * 4];

    const wFilaments = smoothstep(0.66, 0.74, p) * (1.0 - smoothstep(0.84, 0.90, p));
    const wSurface = smoothstep(0.85, 0.93, p);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); gl.disable(gl.DEPTH_TEST);

    if (p > 0.245 && p < 0.91) {
      gl.useProgram(progWeb);
      gl.uniform1f(uWeb.uP, p); gl.uniform1f(uWeb.uTime, t); gl.uniform1f(uWeb.uAspect, aspect);
      gl.enable(gl.DEPTH_TEST);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 514, 240);
      gl.disable(gl.DEPTH_TEST);
      if (wSurface > 0.002) gl.clear(gl.DEPTH_BUFFER_BIT);
    }
    /* amber points sit in the wells; the one in the nearest well lifts out onto the smile's floor
       and becomes the tip of the growing sigma axis, then dissolves into the arrowhead */
    let nd = 0, lead = -1;
    if (p > 0.40 && p < 0.975) {
      const base = projectPoint(viewProj, 0, volatilityY(0, 0) - 0.02, 0);
      for (let i = 0; i < WELLS.length; i++) {
        const [start] = wellOpen(i, p);
        let a = smoothstep(start + 0.03, start + 0.1, p);
        if (i > 0) a *= 1 - smoothstep(0.80, 0.86, p);
        if (a < 0.01) continue;
        const w = WELLS[i], pr = webProject(w.x, w.z, p, aspect, 0.3);
        if (!pr) continue;
        let x = pr.x, y = pr.y, size = vpHeight * 0.55 / pr.depth;
        if (i === 0) {
          lead = nd;
          const m = smoothstep(0.80, 0.87, p);
          x = lerp(x, base.x * 2 - 1, m); y = lerp(y, 1 - base.y * 2, m);
          size = lerp(size, vpHeight * 0.04, m);
          a *= 1 - smoothstep(0.945, 0.975, p);
        }
        dotData[nd * 4] = x; dotData[nd * 4 + 1] = y;
        dotData[nd * 4 + 2] = Math.min(MAX_POINT, Math.max(2, size)); dotData[nd * 4 + 3] = a; nd++;
      }
    }
    const layered = ms && (wFilaments > 0.002 || wSurface > 0.002 || p > 0.87);
    if (layered) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, ms.fbo);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
    }
    if (wFilaments > 0.002) {
      gl.useProgram(progFilament); gl.bindVertexArray(filaments.mesh.vao);
      gl.uniformMatrix4fv(uFil.uViewProj, false, viewProj);
      gl.uniform1f(uFil.uTime, t); gl.uniform1f(uFil.uP, p); gl.uniform1f(uFil.uAlpha, wFilaments * 1.5);
      for (const d of filaments.draws) gl.drawArrays(gl.LINE_STRIP, d.first, d.count);
    }
    const fit = Math.min(1, aspect / 1.52);
    if (wSurface > 0.002) {
      gl.useProgram(progLine);
      const sheetVP = new Float32Array(viewProj);
      for (let i = 0; i < 4; i++) sheetVP[i] *= fit;
      gl.uniformMatrix4fv(uLine.uViewProj, false, sheetVP);
      gl.enable(gl.DEPTH_TEST); gl.depthMask(true);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.bindVertexArray(volSurface.fill.vao);
      gl.uniform1f(uLine.uAlpha, wSurface * 0.95); gl.uniform1f(uLine.uFogDensity, 0.0015);
      gl.drawArrays(gl.TRIANGLES, 0, volSurface.fill.count);
      gl.depthMask(false); gl.blendFunc(gl.ONE, gl.ONE);
      gl.bindVertexArray(volSurface.wire.vao);
      gl.uniform1f(uLine.uAlpha, wSurface * 0.98); gl.uniform1f(uLine.uFogDensity, 0.0012);
      gl.drawArrays(gl.LINES, 0, volSurface.wire.count);
      gl.disable(gl.DEPTH_TEST);   // the rim edges are always in front of the sheet: no depth fight
      gl.bindVertexArray(volSurface.rim.vao);
      gl.uniform1f(uLine.uAlpha, wSurface * 1.15); gl.uniform1f(uLine.uFogDensity, 0.0010);
      gl.drawArrays(gl.TRIANGLES, 0, volSurface.rim.count);
      gl.disable(gl.DEPTH_TEST); gl.depthMask(true);
    }
    /* the vertical sigma axis grows out of the smile's floor */
    const grow = smoothstep(0.87, 0.95, p);
    const baseY = volatilityY(0, 0) - 0.02;
    const axisScale = Math.max(0.001, grow);
    const axisVP = new Float32Array(viewProj);
    for (let i = 0; i < 4; i++) {
      axisVP[12 + i] += viewProj[4 + i] * baseY * (1 - axisScale);
      axisVP[4 + i] *= axisScale;
    }
    const tip = projectPoint(axisVP, ...volSurface.tipWorld);
    if (p > 0.87) {
      gl.useProgram(progLine);
      gl.uniformMatrix4fv(uLine.uViewProj, false, axisVP);
      gl.uniform1f(uLine.uFogDensity, 0.0);
      gl.uniform1f(uLine.uAlpha, smoothstep(0.87, 0.9, p));
      gl.bindVertexArray(volSurface.axis.vao); gl.drawArrays(gl.TRIANGLES, 0, volSurface.axis.count);
      gl.bindVertexArray(volSurface.head.vao); gl.drawArrays(gl.TRIANGLES, 0, volSurface.head.count);
    }
    if (nd) {
      if (lead >= 0 && p > 0.87) { dotData[lead * 4] = tip.x * 2 - 1; dotData[lead * 4 + 1] = 1 - tip.y * 2; }
      gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
      gl.useProgram(progDot); gl.bindVertexArray(dotVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, dotBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, dotData, 0, nd * 4);
      gl.drawArrays(gl.POINTS, 0, nd);
    }

    gl.disable(gl.DEPTH_TEST); gl.bindVertexArray(emptyVao);
    if (layered) {
      /* resolve the smooth line layer and lay it over the scene */
      gl.disable(gl.BLEND);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, ms.fbo);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, fboLines.fbo);
      gl.blitFramebuffer(0, 0, vpWidth, vpHeight, 0, 0, vpWidth, vpHeight, gl.COLOR_BUFFER_BIT, gl.NEAREST);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboScene.fbo);
      gl.viewport(0, 0, vpWidth, vpHeight);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(progCopy);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, fboLines.tex);
      gl.uniform1i(uCopy, 0); gl.uniform1f(uKeep, 1);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.disable(gl.BLEND);
    gl.useProgram(progExtract);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fboTightB.fbo);
    gl.viewport(0, 0, fboTightB.width, fboTightB.height);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, fboScene.tex);
    gl.uniform1i(uExtract.uTex, 0); gl.uniform1f(uExtract.uThreshold, useHdrFloat ? 0.56 : 0.42);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    runBlurPass(fboTightB, fboTightA, fboTightB, 1.75);
    runBlurPass(fboTightB, fboWideA, fboWideB, 2.0);
    runBlurPass(fboWideB, fboWideA, fboWideB, 3.0);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, vpWidth, vpHeight);
    gl.useProgram(progComposite);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, fboScene.tex); gl.uniform1i(uComp.uScene, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, fboTightB.tex); gl.uniform1i(uComp.uBloomTight, 1);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, fboWideB.tex); gl.uniform1i(uComp.uBloomWide, 2);
    gl.uniform1f(uComp.uBloomStrength, 0.72);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.activeTexture(gl.TEXTURE0);
    return tip;
  }
  return { render };
}
const DROP = 0.2;
window.FilmGL = { create };
})();
