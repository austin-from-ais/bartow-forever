// Photomosaic installation viewer.
//
// The room is not rendered here. For each camera angle Unity exported two pictures of
// the room with the wall's tiles painted flat: mid grey (plate A) and black (plate B).
// Undoing the render's colour grading on both gives the light reaching each pixel of the
// wall (A - B) and what is there regardless of tile colour (B), so this page can put any
// picture on the wall and have it lit, shadowed and occluded exactly as in the render:
//
//     pixel = grade( ungrade(B) + (ungrade(A) - ungrade(B)) * tile colour / grey )
//
// The tile colours come from the same photomosaic method as the Unity project: every
// tile picks the library photo whose 3 x 3 layout of colours best fits its part of the
// picture, avoids repeating nearby photos, and is tinted toward its target colour.
//
// The piece can take several shapes. It is drawn in a grid, and a shape is the set of grid
// positions that hold a tile. Unity exported a set of plates for every shape, and the plates
// are what give the wall its outline: where a shape has no tile they show bare wall, and
// nothing is drawn there. A photo is still chosen for every position of the grid, so the
// picture carries on unbroken from one shape to the next.
//
// URL options (for embedding):  ?view=room|wall|detail  &show=still|video|camera
//                               &shape=<key of a shape>  &ui=0

const ASSETS = 'assets/';
const SWAPS_PER_UPDATE = 400;   // tiles allowed to change photo per live update
const REPEAT_PENALTY = 0.02, REPEAT_RADIUS = 3;
const UPDATE_MS = 1000 / 30;
const FADE_MS = 900;
const PLATES_KEPT = 6;          // camera angles held on the GPU at once (two full-size pictures each)
const CONTRAST = 1.14;          // the render's Color Adjustments contrast (+14)

const $ = (id) => document.getElementById(id);
const viewer = $('viewer'), canvas = $('stage'), poster = $('poster'), notice = $('notice');
const clip = $('clip'), camera = $('camera'), rail = $('rail');
const query = new URLSearchParams(location.search);
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

for (const span of rail.querySelectorAll('span')) span.dataset.text = span.textContent;
if (query.get('ui') === '0') viewer.dataset.ui = 'off';

function say(text) {
  notice.textContent = text || '';
  notice.hidden = !text;
}

async function getJson(name) {
  const r = await fetch(ASSETS + name);
  if (!r.ok) throw new Error(name + ' ' + r.status);
  return r.json();
}

function loadImage(name) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error('could not load ' + name));
    im.src = ASSETS + name;
  });
}

// ---------------------------------------------------------------------------
//  Photo matching (a port of MosaicPhotoLibrary / MosaicPhotoWall in the Unity project)
// ---------------------------------------------------------------------------
class PhotoWall {
  constructor(lib, cols, rows, tintStrength) {
    this.lib = lib; this.cols = cols; this.rows = rows; this.tintStrength = tintStrength;
    const n = this.n = cols * rows, count = lib.count;
    this.fl = lib.sub * lib.sub * 3;
    this.features = Float32Array.from(lib.features);
    this.meanLinear = Float32Array.from(lib.meanLinear);
    this.meanGamma = new Float32Array(count * 3);
    for (let p = 0; p < count; p++)
      for (let i = 0; i < this.fl; i++)
        this.meanGamma[p * 3 + i % 3] += this.features[p * this.fl + i] / (lib.sub * lib.sub);

    this.photos = new Int32Array(n);               // photo per grid position
    this.target = new Float32Array(n * 3);         // colour each tile should average to, linear
    this.texels = new Float32Array(n * 4);         // per tile: tint r, g, b and photo number
    this.liveFeat = new Float32Array(n * this.fl);
    this.fitAtMatch = new Float32Array(n).fill(-1);
    this.penalty = new Float32Array(count);
    this.touched = new Int32Array((2 * REPEAT_RADIUS + 1) ** 2);
    this.shortlists = new Array(20 * 20 * 20);
    this.order = new Int32Array(0);                // the tiles of the current shape, scattered, for live swaps
    this.cursor = 0;
    this.byteToLinear = Float32Array.from({ length: 256 }, (_, i) => {
      const c = i / 255;
      return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
    });
  }

  setStill(photos, targetLinear) {
    this.photos.set(photos);
    this.target.set(targetLinear);
    this.fitAtMatch.fill(-1);
    for (let i = 0; i < this.n; i++) this.paint(i);
  }

  // `mask` has one character per grid position, '#' where the shape has a tile. Live pictures
  // only spend their photo swaps on those; the rest of the grid keeps up in colour alone.
  setShape(mask) {
    const order = this.order = Int32Array.from(this.photos.keys()).filter((i) => mask[i] === '#');
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    this.cursor = 0;
  }

  // photos whose average colour is closest to this sRGB colour, worked out once per colour bin
  candidates(r, g, b) {
    const B = 20, clamp = (v) => Math.min(B - 1, Math.max(0, Math.floor(v * B)));
    const ri = clamp(r), gi = clamp(g), bi = clamp(b), bin = (ri * B + gi) * B + bi;
    let list = this.shortlists[bin];
    if (list) return list;
    const cr = (ri + 0.5) / B, cg = (gi + 0.5) / B, cb = (bi + 0.5) / B, mg = this.meanGamma;
    const count = this.lib.count, dist = new Float32Array(count);
    for (let p = 0; p < count; p++) {
      const dr = mg[p * 3] - cr, dg = mg[p * 3 + 1] - cg, db = mg[p * 3 + 2] - cb;
      dist[p] = dr * dr + dg * dg + db * db;
    }
    list = Uint16Array.from({ length: count }, (_, i) => i).sort((a, c) => dist[a] - dist[c]).slice(0, 64);
    return (this.shortlists[bin] = list);
  }

  fit(photo, feat, offset) {
    const f = this.features, o = photo * this.fl;
    let sum = 0;
    for (let i = 0; i < this.fl; i++) { const d = f[o + i] - feat[offset + i]; sum += d * d; }
    return sum / (this.lib.sub * this.lib.sub);
  }

  match(i, feat, offset, mr, mg, mb, current) {
    const list = this.candidates(mr, mg, mb), { cols, rows, photos, penalty, touched } = this;
    const r = Math.floor(i / cols), c = i % cols;
    let touchedCount = 0;
    for (let dr = -REPEAT_RADIUS; dr <= REPEAT_RADIUS; dr++) {
      const rr = r + dr;
      if (rr < 0 || rr >= rows) continue;
      for (let dc = -REPEAT_RADIUS; dc <= REPEAT_RADIUS; dc++) {
        const cc = c + dc;
        if (cc < 0 || cc >= cols || (dr === 0 && dc === 0)) continue;
        const q = photos[rr * cols + cc];
        penalty[q] += REPEAT_PENALTY / (dr * dr + dc * dc);
        touched[touchedCount++] = q;
      }
    }
    let best = list[0], bestCost = Infinity, bestFit = 0;
    for (let k = 0; k < list.length; k++) {
      const p = list[k], fit = this.fit(p, feat, offset);
      let cost = fit + penalty[p] + hash01(i, p) * 0.004;
      if (p === current) cost -= 0.004;
      if (cost < bestCost) { bestCost = cost; best = p; bestFit = fit; }
    }
    for (let t = 0; t < touchedCount; t++) penalty[touched[t]] = 0;
    this.fitAtMatch[i] = bestFit;
    return best;
  }

  paint(i) {
    const p = this.photos[i], s = this.tintStrength, m = this.meanLinear, t = this.target, x = this.texels;
    for (let ch = 0; ch < 3; ch++) {
      const tint = 1 + s * (t[i * 3 + ch] / Math.max(m[p * 3 + ch], 0.02) - 1);
      x[i * 4 + ch] = Math.min(3, Math.max(0.25, tint));
    }
    x[i * 4 + 3] = p;
  }

  // One live frame: `rgba` is (cols*sub) x (rows*sub) sRGB pixels, top row first.
  paintLive(rgba) {
    const { cols, rows, n, fl, liveFeat, target, byteToLinear } = this, s = this.lib.sub;
    const w = cols * s, inv = 1 / (s * s);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i = r * cols + c;
        let k = i * fl, lr = 0, lg = 0, lb = 0;
        for (let sy = 0; sy < s; sy++) {
          let px = ((r * s + sy) * w + c * s) * 4;
          for (let sx = 0; sx < s; sx++, px += 4) {
            const R = rgba[px], G = rgba[px + 1], Bl = rgba[px + 2];
            liveFeat[k++] = R / 255; liveFeat[k++] = G / 255; liveFeat[k++] = Bl / 255;
            lr += byteToLinear[R]; lg += byteToLinear[G]; lb += byteToLinear[Bl];
          }
        }
        target[i * 3] = lr * inv; target[i * 3 + 1] = lg * inv; target[i * 3 + 2] = lb * inv;
      }
    }
    // swap photos where the picture has moved on, scattered across the wall
    let swaps = 0;
    const tiles = this.order.length;
    for (let step = 0; step < tiles && swaps < SWAPS_PER_UPDATE; step++) {
      const i = this.order[this.cursor];
      this.cursor = (this.cursor + 1) % tiles;
      const k = i * fl, known = this.fitAtMatch[i];
      if (known >= 0 && this.fit(this.photos[i], liveFeat, k) <= known * 1.5 + 0.003) continue;
      let mr = 0, mg = 0, mb = 0;
      for (let j = 0; j < fl; j += 3) { mr += liveFeat[k + j]; mg += liveFeat[k + j + 1]; mb += liveFeat[k + j + 2]; }
      this.photos[i] = this.match(i, liveFeat, k, mr * inv, mg * inv, mb * inv, this.photos[i]);
      swaps++;
    }
    for (let i = 0; i < n; i++) this.paint(i);
  }
}

function hash01(a, b) {
  let h = (Math.imul(a, 73856093) ^ Math.imul(b, 19349663)) >>> 0;
  h ^= h >>> 13; h = Math.imul(h, 0x5bd1e995) >>> 0; h ^= h >>> 15;
  return (h & 0xffff) / 65535;
}

// ---------------------------------------------------------------------------
//  Drawing
// ---------------------------------------------------------------------------
const VERT = `#version 300 es
in vec2 aPos;
out vec2 vUv;
void main() {
  vUv = vec2(aPos.x * 0.5 + 0.5, 0.5 - aPos.y * 0.5);   // (0,0) = top-left of the frame
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

const FRAG = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 outColor;

uniform sampler2D uA0, uB0, uA1, uB1;   // plates for the current view and the one fading in
uniform mat3 uH0, uH1;                  // frame position -> position on the wall (0..1, top-left origin)
uniform float uMix;
uniform sampler2D uAtlas, uTiles;
uniform vec2 uGrid;                     // tiles across, tiles down
uniform vec4 uLayout;                   // atlas: cells per row, cell px, photo px, atlas px
uniform float uGap, uGrey, uContrast;
uniform vec2 uPixel;                    // one output pixel, in frame units

const vec2 TAPS[4] = vec2[4](vec2(-0.125, -0.375), vec2(0.375, -0.125), vec2(-0.375, 0.125), vec2(0.125, 0.375));

vec3 tileColour(vec2 wall, vec2 dx, vec2 dy) {
  vec2 g = clamp(wall, 0.0, 0.99999) * uGrid;
  vec2 local = clamp((fract(g) - uGap * 0.5) / (1.0 - uGap), 0.0, 1.0);
  vec4 tile = texelFetch(uTiles, ivec2(floor(g)), 0);
  vec2 slot = vec2(mod(tile.a, uLayout.x), floor(tile.a / uLayout.x));
  vec2 uv = (slot * uLayout.y + (uLayout.y - uLayout.z) * 0.5 + local * uLayout.z) / uLayout.w;
  vec2 scale = uGrid * uLayout.z / ((1.0 - uGap) * uLayout.w);
  return textureGrad(uAtlas, uv, dx * scale, dy * scale).rgb * tile.rgb;
}

// The render's colour grading, per channel: Unity URP's contrast (applied in LogC around
// mid grey) followed by its "Neutral" tonemapping curve. Scene light in, display light out.
vec3 neutralCurve(vec3 x) {
  const float a = 0.2, b = 0.29, c = 0.24, d = 0.272, e = 0.02, f = 0.3;
  return (x * (a * x + c * b) + d * e) / (x * (a * x + b) + d * f) - e / f;
}
vec3 grade(vec3 x) {
  vec3 logc = 0.244161 * log(5.555556 * x + 0.047996) * 0.4342945 + 0.386036;
  logc = (logc - 0.4135884) * uContrast + 0.4135884;
  x = max((pow(vec3(10.0), (logc - 0.386036) / 0.244161) - 0.047996) / 5.555556, 0.0);
  vec3 whiteScale = 1.0 / neutralCurve(vec3(5.3));
  return neutralCurve(x * whiteScale) * whiteScale;
}
// grade() rises steadily, so its inverse is found by halving the search range
vec3 ungrade(vec3 y) {
  vec3 lo = vec3(0.0), hi = vec3(12.0);
  for (int i = 0; i < 18; i++) {
    vec3 mid = 0.5 * (lo + hi);
    vec3 below = step(grade(mid), y);        // 1 where the answer is above mid
    lo = mix(lo, mid, below);
    hi = mix(mid, hi, below);
  }
  return 0.5 * (lo + hi);
}

vec3 view(sampler2D plateA, sampler2D plateB, mat3 H) {
  vec3 b = texture(plateB, vUv).rgb;
  vec3 a = texture(plateA, vUv).rgb;
  vec3 seen = a - b;
  if (max(seen.r, max(seen.g, seen.b)) < 0.0015) return b;   // not the wall
  vec3 base = ungrade(b);
  vec3 light = max(ungrade(min(a, 0.999)) - base, 0.0);

  vec3 w = H * vec3(vUv, 1.0);
  vec2 wall = w.xy / w.z;
  vec2 dx = dFdx(wall) * 0.5, dy = dFdy(wall) * 0.5;             // four samples per pixel below
  vec3 sum = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    vec3 q = H * vec3(vUv + TAPS[i] * uPixel, 1.0);
    sum += grade(base + light * tileColour(q.xy / q.z, dx, dy) / uGrey);
  }
  return sum * 0.25;
}

void main() {
  vec3 c = view(uA0, uB0, uH0);
  if (uMix > 0.0) c = mix(c, view(uA1, uB1, uH1), uMix);
  c = clamp(c, 0.0, 1.0);
  outColor = vec4(mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)), 1.0);
}`;

class Stage {
  constructor(gl, info, lib) {
    this.gl = gl; this.info = info;
    const prog = this.prog = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]]) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      gl.attachShader(prog, sh);
    }
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    gl.useProgram(prog);
    this.u = (name) => gl.getUniformLocation(prog, name);

    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, 'aPos');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    ['uA0', 'uB0', 'uA1', 'uB1', 'uAtlas', 'uTiles'].forEach((name, unit) => gl.uniform1i(this.u(name), unit));
    gl.uniform2f(this.u('uGrid'), info.cols, info.rows);
    gl.uniform4f(this.u('uLayout'), lib.grid, lib.cellPx, lib.contentPx, lib.atlasPx);
    gl.uniform1f(this.u('uGap'), info.gap);
    gl.uniform1f(this.u('uGrey'), info.plateAlbedo);
    gl.uniform1f(this.u('uContrast'), Number(query.get('contrast')) || CONTRAST);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);

    this.tiles = gl.createTexture();
    gl.activeTexture(gl.TEXTURE5);
    gl.bindTexture(gl.TEXTURE_2D, this.tiles);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, info.cols, info.rows);
    this.nearest();

    this.plates = new Map();    // shot file -> { a, b, H }, most recently used last
  }

  nearest() {
    const gl = this.gl;
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
    for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
  }

  // pictures are stored as sRGB so the GPU hands back linear light, correctly filtered
  texture(image, mipmaps) {
    const gl = this.gl, tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE7);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.SRGB8_ALPHA8, gl.RGBA, gl.UNSIGNED_BYTE, image);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mipmaps ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    if (mipmaps) {
      gl.generateMipmap(gl.TEXTURE_2D);
      const aniso = gl.getExtension('EXT_texture_filter_anisotropic');
      if (aniso) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, 4);
    }
    return tex;
  }

  setAtlas(image, lib) {
    const gl = this.gl, max = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    if (image.width > max) {                     // small-GPU fallback: shrink the whole atlas
      const c = document.createElement('canvas');
      c.width = c.height = max;
      c.getContext('2d').drawImage(image, 0, 0, max, max);
      const k = max / image.width;
      gl.uniform4f(this.u('uLayout'), lib.grid, lib.cellPx * k, lib.contentPx * k, max);
      image = c;
    }
    this.atlas = this.texture(image, true);
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, this.atlas);
  }

  // The plates for one camera angle of one shape. `keep` lists shots whose plates are on
  // screen and must stay; beyond PLATES_KEPT the least recently used of the others are dropped.
  async loadView(shot, keep = []) {
    let plate = this.plates.get(shot.file);
    if (!plate) {
      const [a, b] = await Promise.all([loadImage(plateFile(shot, 'a')), loadImage(plateFile(shot, 'b'))]);
      plate = this.plates.get(shot.file)      // asked for twice at once: keep the first
        || { a: this.texture(a, false), b: this.texture(b, false), H: wallFromFrame(shot.corners) };
    }
    this.plates.delete(shot.file);
    this.plates.set(shot.file, plate);
    for (const [file, old] of this.plates) {
      if (this.plates.size <= PLATES_KEPT) break;
      if (file === shot.file || keep.some((s) => s.file === file)) continue;
      this.gl.deleteTexture(old.a);
      this.gl.deleteTexture(old.b);
      this.plates.delete(file);
    }
    return plate;
  }

  has(shot) { return this.plates.has(shot.file); }

  bindView(slot, shot) {
    const gl = this.gl, p = this.plates.get(shot.file);
    gl.activeTexture(gl.TEXTURE0 + slot * 2); gl.bindTexture(gl.TEXTURE_2D, p.a);
    gl.activeTexture(gl.TEXTURE1 + slot * 2); gl.bindTexture(gl.TEXTURE_2D, p.b);
    gl.uniformMatrix3fv(this.u('uH' + slot), false, p.H);
  }

  setTiles(texels) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE5);
    gl.bindTexture(gl.TEXTURE_2D, this.tiles);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.info.cols, this.info.rows, gl.RGBA, gl.FLOAT, texels);
  }

  // `from` and `to` are shots whose plates are loaded; mix > 0 fades between them
  draw(from, to, mix) {
    const gl = this.gl;
    const w = Math.min(1920, Math.round(canvas.clientWidth * (devicePixelRatio || 1)));
    const h = Math.round(w * 9 / 16);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    gl.viewport(0, 0, w, h);
    gl.uniform2f(this.u('uPixel'), 1 / w, 1 / h);
    this.bindView(0, from);
    this.bindView(1, mix > 0 ? to : from);
    gl.uniform1f(this.u('uMix'), mix);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}

function plateFile(shot, kind) { return 'shapes/' + shot.file + '_' + kind + '.jpg'; }

// 3 x 3 matrix (column-major, for GLSL) taking a point in the frame (0..1, top-left origin)
// to a point on the wall (0..1, top-left origin). `corners` = where the wall's top-left,
// top-right, bottom-right and bottom-left land in the frame, as x, y with y running UP.
function wallFromFrame(corners) {
  const [x0, y0, x1, y1, x2, y2, x3, y3] = corners.map((v, i) => (i % 2 ? 1 - v : v));
  const dx1 = x1 - x2, dx2 = x3 - x2, sx = x0 - x1 + x2 - x3;
  const dy1 = y1 - y2, dy2 = y3 - y2, sy = y0 - y1 + y2 - y3;
  const den = dx1 * dy2 - dx2 * dy1;
  const g = (sx * dy2 - dx2 * sy) / den, h = (dx1 * sy - sx * dy1) / den;
  // wall -> frame
  const a = x1 - x0 + g * x1, b = x3 - x0 + h * x3, c = x0;
  const d = y1 - y0 + g * y1, e = y3 - y0 + h * y3, f = y0;
  // inverse (adjugate; scale does not matter for a projective map)
  const A = e - f * h, B = c * h - b, C = b * f - c * e;
  const D = f * g - d, E = a - c * g, F = c * d - a * f;
  const G = d * h - e * g, H = b * g - a * h, I = a * e - b * d;
  return new Float32Array([A, D, G, B, E, H, C, F, I]);
}

// ---------------------------------------------------------------------------
//  The viewer
// ---------------------------------------------------------------------------
async function start() {
  let info, lib;
  try {
    [info, lib] = await Promise.all([getJson('mosaic.json'), getJson('library.json')]);
  } catch (err) {
    say('The viewer files are missing. Export the plates from Unity, then run web_build_assets.py.');
    return;
  }

  // what is on screen is one camera angle of one shape; `at` is showing, `to` is fading in
  const shapes = info.shapes, angles = shapes[0].shots.map((s) => s.label.toLowerCase());
  const shotOf = (place) => shapes[place.shape].shots[place.view];
  let at = {
    shape: Math.max(0, shapes.findIndex((s) => s.key === query.get('shape'))),
    view: Math.max(0, angles.indexOf(query.get('view'))),
  };
  let to = at, asked = at;
  poster.src = ASSETS + plateFile(shotOf(at), 'ref');
  rail.elements.view.value = String(at.view);

  // one button per shape, if the page has a place for them
  const shapeBox = $('shapes');
  if (shapeBox && shapes.length > 1) {
    shapes.forEach((shape, i) => {
      const label = document.createElement('label'), input = document.createElement('input');
      const span = document.createElement('span');
      input.type = 'radio'; input.name = 'shape'; input.value = String(i); input.checked = i === at.shape;
      span.textContent = span.dataset.text = shape.label;
      label.append(input, span);
      shapeBox.append(label);
    });
    shapeBox.closest('fieldset').hidden = false;
  }
  const chosen = (e) => (e.target.name === 'view' ? { shape: asked.shape, view: Number(e.target.value) }
    : e.target.name === 'shape' ? { shape: Number(e.target.value), view: asked.view } : null);

  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
  if (!gl) {
    // no WebGL 2: the views and shapes still work as plain pictures of the still mosaic
    for (const input of rail.elements.show) input.disabled = input.value !== 'still';
    rail.addEventListener('change', (e) => {
      const place = chosen(e);
      if (place) poster.src = ASSETS + plateFile(shotOf(asked = place), 'ref');
    });
    return;
  }

  const stage = new Stage(gl, info, lib);
  const wall = new PhotoWall(lib, info.cols, info.rows, info.tintStrength);
  wall.setStill(info.photos, info.targetLinear);
  wall.setShape(shapes[at.shape].mask);
  stage.setTiles(wall.texels);

  const [atlas] = await Promise.all([loadImage('atlas.jpg'), stage.loadView(shotOf(at))]);
  stage.setAtlas(atlas, lib);

  // live sources are read through a tiny canvas: a few pixels per tile
  const reader = document.createElement('canvas');
  reader.width = info.cols * lib.sub;
  reader.height = info.rows * lib.sub;
  const rctx = reader.getContext('2d', { willReadFrequently: true });

  let show = 'still', fadeStart = 0, lastUpdate = 0, dirty = true, cameraStream = null;

  function readFrame(video, mirror) {
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw || !vh || video.readyState < 2) return false;
    const aspect = reader.width / reader.height;       // crop the source to the wall's shape
    let sw = vw, sh = vh;
    if (vw / vh > aspect) sw = vh * aspect; else sh = vw / aspect;
    rctx.setTransform(mirror ? -1 : 1, 0, 0, 1, mirror ? reader.width : 0, 0);
    rctx.drawImage(video, (vw - sw) / 2, (vh - sh) / 2, sw, sh, 0, 0, reader.width, reader.height);
    wall.paintLive(rctx.getImageData(0, 0, reader.width, reader.height).data);
    return true;
  }

  function frame(now) {
    requestAnimationFrame(frame);
    if (show !== 'still' && now - lastUpdate >= UPDATE_MS) {
      const video = show === 'video' ? clip : camera;
      if (readFrame(video, show === 'camera')) { stage.setTiles(wall.texels); lastUpdate = now; dirty = true; }
    }
    let mix = 0;
    if (to !== at) {
      mix = reducedMotion ? 1 : Math.min(1, (now - fadeStart) / FADE_MS);
      mix = mix * mix * (3 - 2 * mix);
      dirty = true;
      if (mix >= 1) { at = to; mix = 0; }
    }
    if (!dirty && canvas.width === Math.min(1920, Math.round(canvas.clientWidth * (devicePixelRatio || 1)))) return;
    stage.draw(shotOf(at), shotOf(to), mix);
    dirty = false;
    if (viewer.dataset.state !== 'live') viewer.dataset.state = 'live';
  }

  // fetch the current shape's other camera angles ahead of time
  function fetchAhead() {
    const here = to;
    shapes[here.shape].shots.forEach((shot) => {
      if (to === here && !stage.has(shot)) stage.loadView(shot, [shotOf(at), shotOf(to)]).catch(() => {});
    });
  }

  // Fades to another camera angle, another shape, or both. The latest request wins.
  async function go(place) {
    if (place.shape === asked.shape && place.view === asked.view) return;
    asked = place;
    try {
      await stage.loadView(shotOf(place), [shotOf(at), shotOf(to)]);
    } catch (err) {
      if (asked !== place) return;
      asked = to;                                       // so that choosing it again tries again
      say('That picture could not be loaded. Check your connection and choose it again.');
      return;
    }
    if (asked !== place) return;                        // something else was chosen while this loaded
    say('');
    if (to !== at) at = to;                             // finish any fade already running
    if (place.shape !== to.shape) wall.setShape(shapes[place.shape].mask);
    to = place;
    fadeStart = performance.now();
    viewer.dataset.shape = shapes[place.shape].key;     // lets a host page style or test against the current shape
    fetchAhead();
  }

  function stopCamera() {
    if (cameraStream) cameraStream.getTracks().forEach((t) => t.stop());
    cameraStream = null;
    camera.srcObject = null;
  }

  async function setShow(kind) {
    say('');
    if (kind !== 'video') clip.pause();
    if (kind !== 'camera') stopCamera();

    if (kind === 'video') {
      try { await clip.play(); } catch (err) { say('The video could not start. Choose Video again.'); kind = 'still'; }
    } else if (kind === 'camera') {
      try {
        if (!navigator.mediaDevices) throw Object.assign(new Error(), { name: 'NotSupportedError' });
        cameraStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 360, facingMode: 'user' }, audio: false });
        camera.srcObject = cameraStream;
        await camera.play();
      } catch (err) {
        stopCamera();
        say(err.name === 'NotAllowedError'
          ? 'Camera access is blocked. Allow the camera for this page in your browser, then choose Your camera again.'
          : err.name === 'NotFoundError' || err.name === 'OverconstrainedError'
            ? 'No camera was found on this device.'
            : 'The camera is not available here. It needs a secure (https) page that is allowed to use it.');
        kind = 'still';
      }
    }

    show = kind;
    rail.elements.show.value = kind;
    viewer.dataset.show = kind;          // lets a host page style or test against the current source
    if (kind === 'still') {
      wall.setStill(info.photos, info.targetLinear);
      stage.setTiles(wall.texels);
      dirty = true;
    }
  }

  rail.addEventListener('change', (e) => {
    const place = chosen(e);
    if (place) go(place);
    else setShow(e.target.value);
  });
  rail.addEventListener('submit', (e) => e.preventDefault());
  addEventListener('resize', () => { dirty = true; });
  document.addEventListener('visibilitychange', () => { if (document.hidden && show === 'camera') setShow('still'); });

  requestAnimationFrame(frame);
  const wanted = query.get('show');
  if (wanted === 'video' || wanted === 'camera') setShow(wanted);
  viewer.dataset.shape = shapes[at.shape].key;
  fetchAhead();
}

start().catch((err) => {
  console.error(err);
  say('The viewer could not start in this browser.');
});
