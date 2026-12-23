/* 360 drone-panorama viewer — own engine, no libraries.
   Cube panoramas as a 3-level tile pyramid (512 px tiles), drawn with WebGL; points of interest are DOM
   elements pinned to directions. Tour content comes from tour/tour.json (see tools/extract.py).          */
(() => {
'use strict';
const $ = (s) => document.querySelector(s);
const cv = $('#gl'), fadeCv = $('#fade'), spotsEl = $('#spots'), strip = $('#strip'), loadingEl = $('#loading');
const DEG = Math.PI / 180;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const MOBILE = matchMedia('(pointer: coarse)').matches;
// inside the MAOZ app: ?embed=1 = the full viewer in the Piraeus modal; ?embed=preview = the small live tile on the
// Piraeus page (no bars, no logo - the tile is never touched, a click on it opens the modal)
const EMBED = new URLSearchParams(location.search).get('embed');
const PREVIEW = EMBED === 'preview';
if (PREVIEW) document.documentElement.classList.add('preview');
// Picture quality (2026-12-07, measured against the vendor's krpano tour in the same window and view):
// with plain trilinear mip-mapping the wide view came out visibly softer than the original (it blends in a mip
// level that is twice too coarse). LOD_BIAS -1 samples the tile level itself, which matched the original to the
// decimal; SHARP adds a light unsharp mask only where the picture is ENLARGED (deep zoom), where the original is soft.
const QP = new URLSearchParams(location.search);
// More than one tour lives beside the viewer: ?tour=skyline reads tour-skyline/ (made by scripts/pano360-from-equirect.py
// from the owner's own 360 photographs); without it, THE HARBOUR's tour/. ?theme=skyline dresses the bars in that
// project's colours (style.css).
const TOUR = (QP.get('tour') || '').replace(/[^a-z0-9-]/g, '');
const BASE = TOUR ? 'tour-' + TOUR + '/' : 'tour/';
const THEME = (QP.get('theme') || '').replace(/[^a-z0-9-]/g, '');
if (THEME) document.documentElement.classList.add('theme-' + THEME);
const LOD_BIAS = QP.has('lod') ? Number(QP.get('lod')) : -1;
const SHARP = QP.has('sharp') ? Number(QP.get('sharp')) : 0.6;
const MAX_DPR = MOBILE ? 2 : 3, MAX_PIXELS = MOBILE ? 4.2e6 : 8.4e6;   // the canvas follows the screen up to 4K
const TILE_CAP = MOBILE ? 150 : 320;          // textures kept on the GPU (512 px each)
const MAX_LOADS = 8, UPLOADS_PER_FRAME = 6;

// cube faces in tile order 0..5 (front, right, back, left, up, down): centre, right and up vectors
const FACES = [
  { c: [0, 0, 1], r: [1, 0, 0], u: [0, 1, 0] },
  { c: [1, 0, 0], r: [0, 0, -1], u: [0, 1, 0] },
  { c: [0, 0, -1], r: [-1, 0, 0], u: [0, 1, 0] },
  { c: [-1, 0, 0], r: [0, 0, 1], u: [0, 1, 0] },
  { c: [0, 1, 0], r: [1, 0, 0], u: [0, 0, -1] },
  { c: [0, -1, 0], r: [1, 0, 0], u: [0, 0, 1] },
];

/* ------------------------------------------------------------------ WebGL */
let gl, prog, loc, aniso = null, anisoMax = 1;
function initGL() {
  gl = cv.getContext('webgl', { antialias: false, alpha: false, powerPreference: 'high-performance' });
  if (!gl) { document.body.insertAdjacentHTML('beforeend', '<p style="position:fixed;inset:0;display:grid;place-items:center;color:#fff">הדפדפן לא תומך בתצוגת 360</p>'); return false; }
  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
  gl.getExtension('OES_standard_derivatives');
  prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, `
    attribute vec2 a; uniform vec3 uC, uR, uU, uX, uY, uZ; uniform vec3 uRect; varying vec2 vUv;
    void main() {
      vec2 f = uRect.xy + a * uRect.z;
      vec3 p = uC + (2.0 * f.x - 1.0) * uR + (1.0 - 2.0 * f.y) * uU;
      vUv = a;
      gl_Position = vec4(dot(p, uX), dot(p, uY), 0.0, dot(p, uZ));
    }`));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, `
    #extension GL_OES_standard_derivatives : enable
    precision highp float; varying vec2 vUv; uniform sampler2D uT; uniform float uBias, uSharp;
    void main() {
      vec3 c = texture2D(uT, vUv, uBias).rgb;
      #ifdef GL_OES_standard_derivatives
      if (uSharp > 0.0) {
        vec2 dx = dFdx(vUv), dy = dFdy(vUv);
        float rho = max(length(dx), length(dy)) * 512.0;             // tile texels per screen pixel
        float k = uSharp * (1.0 - smoothstep(1.0, 1.7, rho));        // only where the picture is enlarged
        if (k > 0.0) {
          float st = max(1.0, 1.0 / max(rho, 0.25)); dx *= st; dy *= st;   // reach at least one texel
          vec3 n = texture2D(uT, vUv + dx, uBias).rgb + texture2D(uT, vUv - dx, uBias).rgb + texture2D(uT, vUv + dy, uBias).rgb + texture2D(uT, vUv - dy, uBias).rgb;
          c = clamp(c + k * (c - 0.25 * n), 0.0, 1.0);
        }
      }
      #endif
      gl_FragColor = vec4(c, 1.0);
    }`));
  gl.linkProgram(prog);
  gl.useProgram(prog);
  loc = {};
  for (const n of ['uC', 'uR', 'uU', 'uX', 'uY', 'uZ', 'uRect', 'uT', 'uBias', 'uSharp']) loc[n] = gl.getUniformLocation(prog, n);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
  const a = gl.getAttribLocation(prog, 'a');
  gl.enableVertexAttribArray(a);
  gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 0, 0);
  gl.disable(gl.DEPTH_TEST);
  gl.disable(gl.CULL_FACE);
  gl.uniform1i(loc.uT, 0);
  gl.uniform1f(loc.uBias, LOD_BIAS); gl.uniform1f(loc.uSharp, SHARP);
  aniso = gl.getExtension('EXT_texture_filter_anisotropic');
  anisoMax = aniso ? Math.min(16, gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)) : 1;
  return true;
}

/* ------------------------------------------------------------------ state */
let tour = null, scene = null;                 // scene = { def, tiles: Map }
const view = { h: 0, v: 0, fov: 90 }, vel = { h: 0, v: 0 };
let fovTarget = 90, dirty = true, W = 1, H = 1, dpr = 1;
let autorotate = false, lastTouch = 0, frameNo = 0, activeLoads = 0;
let aim = null;                                // { h, v }: the view is turning by itself towards a point
const uploadQueue = [];
let cam = null;                                // per-frame camera basis

function resize() {
  W = cv.clientWidth || innerWidth; H = cv.clientHeight || innerHeight;
  dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR, Math.sqrt(MAX_PIXELS / Math.max(1, W * H)));
  const w = Math.max(1, Math.round(W * dpr)), h = Math.max(1, Math.round(H * dpr));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  $('#thumbs').classList.toggle('scroll', strip.scrollWidth > strip.clientWidth + 2);
  previewFit();
  dirty = true;
}
// the tile in the app is a wide strip (up to 3.6:1): at the tour's own 90° the sides would span 150° and stretch, so the
// horizontal field is capped at 120° and the camera looks a little down to keep the marina in the picture
function previewFit() {
  if (!PREVIEW || !scene) return;
  const d = scene.def.view, f = Math.min(d.fov, 2 * Math.atan(Math.tan(60 * DEG) * H / W) / DEG);
  view.h = d.h; view.v = d.v + (d.fov - f) * 0.18; view.fov = fovTarget = f;
}
const topPx = () => (scene ? Math.max(4096, scene.def.levels[scene.def.levels.length - 1]) : 4096);
const fovMin = () => clamp(2 * Math.atan(H / topPx()) / DEG, 12, 60);   // one screen pixel per panorama pixel of the top level
const fovMax = () => (scene ? scene.def.view.fovmax : 90);

function camera() {
  const h = view.h * DEG, p = -view.v * DEG, f = 1 / Math.tan(view.fov * DEG / 2), asp = W / H;
  const F = [Math.cos(p) * Math.sin(h), Math.sin(p), Math.cos(p) * Math.cos(h)];
  const R = [Math.cos(h), 0, -Math.sin(h)];
  const U = [-Math.sin(p) * Math.sin(h), Math.cos(p), -Math.sin(p) * Math.cos(h)];
  return { F, R, U, f, asp, X: R.map((x) => x * f / asp), Y: U.map((x) => x * f),
    halfDiag: Math.atan(Math.tan(view.fov * DEG / 2) * Math.hypot(1, asp)) };
}

/* ------------------------------------------------------------------ tiles */
const tileKey = (face, lv, r, c) => face + '/' + lv + '/' + r + '_' + c;
function tile(sc, face, lv, r, c) {
  const k = tileKey(face, lv, r, c);
  let t = sc.tiles.get(k);
  if (!t) { t = { k, state: 0, tex: null, used: 0 }; sc.tiles.set(k, t); }
  return t;
}
function loadTile(sc, t, done) {
  if (t.state !== 0) return;
  t.state = 1; activeLoads++;
  const img = new Image();
  img.decoding = 'async';
  const fin = (ok) => {
    activeLoads--;
    if (ok && sc.alive) uploadQueue.push({ sc, t, img, done }); else { t.state = ok ? 0 : 3; if (done) done(); }
    dirty = true;
  };
  img.onload = () => (img.decode ? img.decode().then(() => fin(true), () => fin(true)) : fin(true));
  img.onerror = () => fin(false);
  img.src = BASE + (sc.def.src || sc.def.id) + '/' + t.k + '.jpg';   // src: another panorama that is the same photograph
}
function upload(job) {
  const { sc, t, img, done } = job;
  if (!sc.alive) { t.state = 0; return; }
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, img);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  if (aniso) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, anisoMax);
  t.tex = tex; t.state = 2; t.used = frameNo;
  if (done) done();
}
function freeScene(sc) {
  sc.alive = false;
  for (const t of sc.tiles.values()) if (t.tex) gl.deleteTexture(t.tex);
  sc.tiles.clear();
}
function evict(sc) {
  let n = 0;
  for (const t of sc.tiles.values()) if (t.state === 2) n++;
  if (n <= TILE_CAP) return;
  const old = [...sc.tiles.values()].filter((t) => t.state === 2 && t.k[2] !== '0' && t.used < frameNo - 30).sort((a, b) => a.used - b.used);
  for (const t of old.slice(0, n - TILE_CAP)) { gl.deleteTexture(t.tex); t.tex = null; t.state = 0; }
}

/* ------------------------------------------------------------------ render */
function wantedLevel() {
  // the cube is flat, so the same tile is spread over more screen pixels away from the centre of the picture
  // (x (1 + tan^2) of the angle): the level is chosen for a point between the centre and the corner, not the centre
  const edge = Math.min(4, 1 + 0.5 * Math.pow(Math.tan(cam ? cam.halfDiag : 0.9), 2));
  const pxPerTan = (H * dpr) / (2 * Math.tan(view.fov * DEG / 2)) * 1.25 * edge;
  const lv = scene.def.levels, max = lv.length - 1;
  let l = 0;
  while (l < max && lv[l] / 2 < pxPerTan) l++;
  return l;
}
function visibleTiles(lv, out) {
  const n = 2 << lv, s = 1 / n, rad = Math.atan(Math.SQRT2 / n) + 0.02;
  for (let f = 0; f < 6; f++) {
    const { c, r, u } = FACES[f];
    for (let row = 0; row < n; row++) for (let col = 0; col < n; col++) {
      const a = 2 * (col + 0.5) * s - 1, b = 1 - 2 * (row + 0.5) * s;
      const x = c[0] + a * r[0] + b * u[0], y = c[1] + a * r[1] + b * u[1], z = c[2] + a * r[2] + b * u[2];
      const d = (x * cam.F[0] + y * cam.F[1] + z * cam.F[2]) / Math.hypot(x, y, z);
      const ang = Math.acos(clamp(d, -1, 1));
      if (ang < cam.halfDiag + rad) out.push({ f, lv, row, col, s, ang });
    }
  }
  return out;
}
function drawTile(v, t) {
  const F = FACES[v.f];
  gl.uniform3fv(loc.uC, F.c); gl.uniform3fv(loc.uR, F.r); gl.uniform3fv(loc.uU, F.u);
  gl.uniform3f(loc.uRect, v.col * v.s, v.row * v.s, v.s);
  gl.bindTexture(gl.TEXTURE_2D, t.tex);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  t.used = frameNo;
}
function render() {
  frameNo++;
  cam = camera();
  gl.viewport(0, 0, cv.width, cv.height);
  gl.clearColor(0.05, 0.07, 0.09, 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  if (!scene) return;
  gl.uniform3fv(loc.uX, cam.X); gl.uniform3fv(loc.uY, cam.Y); gl.uniform3fv(loc.uZ, cam.F);
  const top = wantedLevel();
  const pending = [];
  for (let lv = 0; lv <= top; lv++) {
    for (const v of visibleTiles(lv, [])) {
      const t = tile(scene, v.f, lv, v.row, v.col);
      if (t.state === 2) drawTile(v, t);
      else if (t.state === 0) pending.push({ t, pri: v.ang + (top - lv) * 0.6 });
    }
  }
  if (pending.length) {
    pending.sort((a, b) => a.pri - b.pri);
    for (const p of pending) { if (activeLoads >= MAX_LOADS) break; loadTile(scene, p.t); }
  }
  evict(scene);
}

/* ------------------------------------------------------------------ points of interest */
let spots = [];
const HEB = /[֐-׿]/;
function dirOf(ath, atv) {
  const h = ath * DEG, v = atv * DEG;
  return [Math.cos(v) * Math.sin(h), -Math.sin(v), Math.cos(v) * Math.cos(h)];
}
// Distance from the view to a point's place (owner 2026-12-14: "hovering a point shows how far it is from where I am").
// AIR distance - a straight line over the ground (great circle, haversine), not the way by road or on foot. From = the
// view's lat / lon (the drone's GPS, from the photograph); to = tour.places[point id] (scripts/pano360-tours/<tour>.json
// "places", each with its public source). No place, or a view with no position = no distance.
function haversine(lat1, lon1, lat2, lon2) {
  const R = 6371008.8, p1 = lat1 * DEG, p2 = lat2 * DEG, dp = (lat2 - lat1) * DEG, dl = (lon2 - lon1) * DEG;
  const a = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
}
function distanceTo(hs) {
  const pl = tour.places && tour.places[hs.place || hs.id], d = scene.def;
  if (!pl || !isFinite(pl.lat) || !isFinite(pl.lon) || !d.lat || !d.lon || PREVIEW) return null;
  return haversine(d.lat, d.lon, pl.lat, pl.lon);
}
// up to 1,000 m: metres to the nearest 10; above: km with one decimal. The page's language (?lang=, else the framing
// page's <html lang>, read at every hover so a live switch follows), Hebrew by default.
function distText(el, m, name) {
  const he = galLang() === 'he', r = Math.round(m / 10) * 10;
  const val = m < 10 ? (he ? 'פחות מ־10 מ׳' : 'under 10 m')
    : r < 1000 ? r + (he ? ' מ׳' : ' m')
    : (m / 1000).toFixed(1) + (he ? ' ק״מ' : ' km');
  el.dir = he ? 'rtl' : 'ltr';
  // the figure only, no "straight line" note (the owner, 2026-12-14)
  el.innerHTML = '<b></b>';
  el.firstChild.textContent = val;
  if (name) {                                    // a round logo shows no name of its own: the name first, then how far it is
    const n = document.createElement('div'); n.className = 'nm'; n.dir = 'ltr'; n.textContent = name; el.prepend(n);
  }
}
function buildSpots() {
  spotsEl.textContent = '';
  spots = [];
  const k = (W < 720 || H < 520) ? 0.72 : 1;
  for (const hs of scene.def.hotspots) {
    if (hs.layer ? !shown(hs.layer) : solo() && !hs.icon) continue;     // a closed layer; an open one with a button has the picture to itself, with the logos
    const far = hs.tour !== undefined;                     // a point that leads into another tour of this viewer
    const target = !far && hs.goto && tour.scenes.find((s) => s.id === hs.goto);
    // a point that leads to a panorama carries that panorama's name, unless the tour file gives it its own (label)
    const text = hs.label || (target ? target.title : hs.text);
    if (!text && !hs.icon) continue;
    const el = document.createElement('div');
    el.className = 'spot' + (hs.goto || hs.image || far ? ' link' : '') + (hs.layer ? ' lay' : '') + (hs.icon && !hs.layer && !(solo() && hs.layerLine) ? ' logo' : '');     // a raised logo's own stem passes behind the labels
    const line = Math.round(((solo() && hs.layerLine) || hs.line) * k);
    // shift: the label / logo sits to the side of its point; a logo's stem leans over to it
    const side = Math.round(((solo() && hs.layerShift) || hs.shift || 0) * k), lean = hs.icon && side;
    let inner = '<div class="stem" style="height:' + (lean ? Math.hypot(side, line + hs.iconSize * k / 2).toFixed(1) + 'px;transform-origin:50% 100%;transform:rotate(' + Math.atan2(side, line + hs.iconSize * k / 2).toFixed(4) + 'rad)' : line + 'px') + '"></div><div class="dot"></div>';
    if (hs.icon) {
      const s = Math.round(hs.iconSize * k);
      inner += '<img class="icon" draggable="false" alt="" src="' + BASE + hs.icon + '" style="bottom:' + line + 'px;left:' + side + 'px;width:' + s + 'px;height:' + s + 'px">';
    } else {
      // shift: the label sits to the side of its stem (scripts/pano360-layout.py), so that two can share a row
      inner += '<div class="tag" style="bottom:' + line + 'px' + (hs.shift ? ';left:' + Math.round(hs.shift * k) + 'px' : '') + '"></div>';
    }
    el.innerHTML = inner;
    const tag = el.querySelector('.tag');
    if (tag) {
      tag.textContent = text; if (HEB.test(text)) tag.dir = 'rtl';
    }
    else if (text && !hs.layer) el.querySelector('.icon').title = text;
    const hit = el.querySelector('.tag, .icon');
    hit.dataset.spot = hs.id;
    // how far it is (owner 2026-12-14): a small chip ABOVE the label / logo, shown while the pointer is on it. It is a
    // pointer-events:none sibling of the hit target that never overlaps it and never moves or resizes it, so showing it
    // cannot pull the label out from under the pointer (hover-must-not-ride-a-moving-element).
    const metres = distanceTo(hs);
    let distEl = null;
    if (metres !== null) {
      distEl = document.createElement('div');
      distEl.className = 'dist';
      distEl.setAttribute('aria-hidden', 'true');
      if (tag) tag.appendChild(distEl);           // inside the tag, absolutely placed above it: the tag keeps its size
      else { distEl.style.bottom = (line + Math.round(hs.iconSize * k) + 6) + 'px'; distEl.style.left = side + 'px'; el.appendChild(distEl); }
    }
    hit.addEventListener('pointerenter', () => { if (distEl) distText(distEl, metres, hs.icon && hs.layer ? text : ''); el.classList.add('front'); });
    hit.addEventListener('pointerleave', () => el.classList.remove('front'));
    spotsEl.appendChild(el);
    // a pinned point (the project's own logo) is never lost: while its logo is outside the picture a small copy waits at
    // the edge of the screen on the side it lies, with an arrow towards it, and takes the same click
    let dock = null;
    if (hs.pin && hs.icon && !PREVIEW) {
      dock = document.createElement('div');
      dock.className = 'dock';
      dock.style.display = 'none';
      dock.innerHTML = '<div class="arrow"></div><img class="icon" draggable="false" alt="" src="' + BASE + hs.icon + '">';
      dock.querySelector('.icon').dataset.spot = hs.id;
      if (text) dock.querySelector('.icon').title = text;
      spotsEl.appendChild(dock);
    }
    spots.push({ hs, el, dock, d: dirOf(hs.ath, hs.atv), shown: true, docked: false, rise: hs.icon ? line + Math.round(hs.iconSize * k) / 2 : line });
  }
}
function placeSpots() {
  for (const s of spots) {
    const d = s.d;
    const z = d[0] * cam.F[0] + d[1] * cam.F[1] + d[2] * cam.F[2];
    let show = z > 0.05, x = 0, y = 0;
    if (show) {
      x = ((d[0] * cam.X[0] + d[1] * cam.X[1] + d[2] * cam.X[2]) / z * 0.5 + 0.5) * W;
      y = (0.5 - (d[0] * cam.Y[0] + d[1] * cam.Y[1] + d[2] * cam.Y[2]) / z * 0.5) * H;
      show = x > -260 && x < W + 260 && y > -40 && y < H + 340;
    }
    if (show !== s.shown) { s.el.style.display = show ? '' : 'none'; s.shown = show; }
    if (show) s.el.style.transform = 'translate3d(' + x.toFixed(1) + 'px,' + y.toFixed(1) + 'px,0)';
    if (s.dock) placeDock(s, z, x, y - s.rise);
  }
}
// the edge copy of a pinned point: (lx, ly) is the middle of its logo when the point is in front of the camera
let dockBox = { w: 0, h: 0, right: -1, top: 1e9 };
function placeDock(s, z, lx, ly) {
  const front = z > 0.05;
  const seen = front && lx > 30 && lx < W - 30 && ly > 30 && ly < H - 30;
  if (seen === s.docked) { s.dock.style.display = seen ? 'none' : ''; s.docked = !seen; }
  if (seen) return;
  const d = s.d;
  let vx = front ? lx - W / 2 : d[0] * cam.R[0] + d[1] * cam.R[1] + d[2] * cam.R[2];
  let vy = front ? ly - H / 2 : -(d[0] * cam.U[0] + d[1] * cam.U[1] + d[2] * cam.U[2]);
  if (Math.abs(vx) + Math.abs(vy) < 1e-4) vx = 1;                      // exactly behind: to the right
  const small = W < 720 || H < 520;
  const mx = small ? 40 : 58, top = small ? 104 : 140, bottom = small ? 84 : 104;   // clear of the buttons above and the tool bar below
  const t = Math.min((W / 2 - mx) / Math.max(1e-6, Math.abs(vx)), (vy < 0 ? H / 2 - top : H / 2 - bottom) / Math.max(1e-6, Math.abs(vy)));
  const px = W / 2 + vx * t;
  let py = H / 2 + vy * t;
  if (dockBox.w !== W || dockBox.h !== H) {                              // the company logo in the corner: the pointer stays off it
    const b = document.getElementById('brand'), r = b && getComputedStyle(b).display !== 'none' ? b.getBoundingClientRect() : null;
    dockBox = { w: W, h: H, right: r ? r.right + 44 : -1, top: r ? r.top - 44 : 1e9 };
  }
  if (px < dockBox.right && py > dockBox.top) py = dockBox.top;
  s.dock.style.transform = 'translate3d(' + px.toFixed(1) + 'px,' + py.toFixed(1) + 'px,0)';
  s.dock.firstChild.style.transform = 'rotate(' + (Math.atan2(vx, -vy) / DEG).toFixed(1) + 'deg)';
}
function spotAction(id) {
  const hs = scene.def.hotspots.find((h) => h.id === id);
  if (!hs) return;
  if (hs.tour !== undefined) openTour(hs);
  else if (hs.goto) { if (hs.pin) pressView(hs.goto); else goScene(hs.goto); }
  else if (hs.image) openBox(BASE + hs.image);
  else if (hs.pin && !pressView(scene.def.id)) aim = { h: hs.ath, v: clamp(hs.atv - 18, -90, 90) };   // already in its own photograph: turn to it
}

/* ------------------------------------------------------------------ from one tour to another */
// A point may lead into another tour beside this viewer (SKYLINE's map -> THE HARBOUR in Piraeus): the page is opened
// again on that tour, at the point's panorama, and remembers where it came from (back / backscene) for the way back.
// A stand-alone page that carries one tour only (scripts/build-tour-site.mjs marks it "alone") follows the point's
// public address instead.
function tourUrl(name, sceneId, back, backScene) {
  const q = new URLSearchParams(location.search);
  if (name) q.set('tour', name); else q.delete('tour');
  if (back !== undefined) { q.set('back', back || '-'); q.set('backscene', backScene || ''); } else { q.delete('back'); q.delete('backscene'); }
  const qs = q.toString();
  return location.pathname + (qs ? '?' + qs : '') + (sceneId ? '#' + sceneId : '');
}
function openTour(hs) {
  if (tour.alone) { if (hs.href) location.href = hs.href; return; }
  location.replace(tourUrl(hs.tour, hs.goto, TOUR, scene.def.id));
}
const BACK = (QP.get('back') || '').replace(/[^a-z0-9-]/g, ''), BACK_SCENE = (QP.get('backscene') || '').replace(/[^a-zA-Z0-9_-]/g, '');
function buildBack() {
  if (!BACK || PREVIEW) return;
  const name = BACK === '-' ? '' : BACK;
  const b = document.createElement('button');
  b.className = 'thumb back';
  b.textContent = '\u2039';
  b.addEventListener('click', () => location.replace(tourUrl(name, BACK_SCENE)));
  strip.insertBefore(b, strip.firstChild);
  fetch((name ? 'tour-' + name + '/' : 'tour/') + 'tour.json').then((r) => r.json()).then((t) => { b.textContent = '\u2039 ' + (t.short || t.title); resize(); }).catch(() => {});
}

/* ------------------------------------------------------------------ compass */
const compassCv = $('#compassCv'), cctx = compassCv.getContext('2d');
function drawCompass() {
  const w = compassCv.width, h = compassCv.height, pxPerDeg = 4, mid = w / 2;
  const bearing = (scene ? scene.def.heading : 0) + view.h;
  cctx.clearRect(0, 0, w, h);
  cctx.fillStyle = '#fff'; cctx.strokeStyle = '#fff';
  cctx.shadowColor = 'rgba(0,0,0,.75)'; cctx.shadowBlur = 5;
  cctx.font = '700 22px Assistant, Arial'; cctx.textAlign = 'center'; cctx.textBaseline = 'top';
  const first = Math.ceil((bearing - mid / pxPerDeg) / 5) * 5;
  for (let a = first; a <= bearing + mid / pxPerDeg; a += 5) {
    const x = mid + (a - bearing) * pxPerDeg, m = ((a % 360) + 360) % 360;
    const big = m % 90 === 0, mid45 = m % 45 === 0;
    cctx.globalAlpha = big ? 1 : 0.8;
    cctx.fillRect(x - (big ? 1.5 : 0.75), 0, big ? 3 : 1.5, big ? 16 : mid45 ? 12 : 7);
    if (big) cctx.fillText('NESW'[m / 90], x, 22);
  }
  cctx.globalAlpha = 1;
}

/* ------------------------------------------------------------------ scenes */
let switching = false;
function goScene(id, opts) {
  const def = tour.scenes.find((s) => s.id === id);
  if (!def || switching || (scene && scene.def.id === id)) return;
  switching = true;
  const next = { def, tiles: new Map(), alive: true };
  const spin = setTimeout(() => loadingEl.classList.add('on'), 250);
  let left = 24;
  const ready = () => {
    if (--left > 0) return;
    clearTimeout(spin); loadingEl.classList.remove('on');
    const prev = scene;
    if (prev) {                                  // freeze the current picture and fade it out over the new one
      render();
      fadeCv.width = cv.width; fadeCv.height = cv.height;
      fadeCv.getContext('2d').drawImage(cv, 0, 0);
      fadeCv.className = 'on';
    }
    scene = next;
    view.h = def.view.h; view.v = def.view.v; view.fov = fovTarget = clamp(def.view.fov, fovMin(), def.view.fovmax);
    previewFit();
    vel.h = vel.v = 0; aim = null;
    buildSpots();
    if ((tour.layers || []).some((d) => shown(d.id))) aimLayer();
    markThumb();
    galSync();
    if (!EMBED) { try { history.replaceState(null, '', '#' + def.id); } catch (e) { /* file:// */ } }
    dirty = true;
    if (prev) {
      freeScene(prev);
      requestAnimationFrame(() => requestAnimationFrame(() => { fadeCv.className = 'on out'; setTimeout(() => { fadeCv.className = ''; }, 760); }));
    }
    switching = false;
    if (opts && opts.then) opts.then();
  };
  for (let f = 0; f < 6; f++) for (let r = 0; r < 2; r++) for (let c = 0; c < 2; c++) loadTile(next, tile(next, f, 0, r, c), ready);
}
function buildThumbs() {
  for (const s of tour.scenes) {
    const b = document.createElement('button');
    b.className = 'thumb'; b.dataset.scene = s.id;
    b.textContent = s.title;
    b.addEventListener('click', () => pressView(s.id));
    strip.appendChild(b);
  }
}
/* layers: groups of points that are closed until their button in the top menu is pressed (owner 2026-12-23: the hotels
   around SKYLINE, "a click brings up all the hotels, not open by default"). tour.layers = [{ id, label: { he, en } }],
   a point belongs to one by its "layer". Opening one turns the view to its points: they may lie behind the camera. */
const layersOn = new Set();
let layerBtns = [];
// a layer with a button of its own (the hotels) is open: it alone has the picture to itself
const solo = () => (tour.layers || []).some((d) => d.label && layersOn.has(d.id));
// one without a button (the supermarket) stands among the ordinary labels only in the view it opens with; elsewhere it would cover them
const shown = (id) => { const d = tour.layers.find((x) => x.id === id); return layersOn.has(id) && (d.label || solo() || d.openWith === scene.def.id); };
function aimLayer() {
  const a = scene.def.hotspots.filter((h) => h.layer && !h.aside && layersOn.has(h.layer)).map((h) => h.ath);
  if (!a.length) return;
  const d = a.map((x) => ((x - a[0] + 540) % 360) - 180);     // on the short way round from the first one
  autorotate = false;
  const r = $('#bar [data-act="rotate"]'); if (r) r.classList.remove('on');
  vel.h = vel.v = 0;
  // level, or a little up when the window is too low for the highest label (the menu ends about 92 px from the top)
  const k = (W < 720 || H < 520) ? 0.72 : 1;
  const top = Math.max(...scene.def.hotspots.filter((x) => (layersOn.has(x.layer) && !x.aside) || (solo() && x.layerLine)).map((x) => (solo() && x.layerLine ? x.layerLine + x.iconSize : x.line + (x.iconSize || 27)) * k));
  const ppd = DEG * H / (2 * Math.tan(fovTarget * DEG / 2));
  aim = { h: a[0] + (Math.min(...d) + Math.max(...d)) / 2, v: clamp((H / 2 - 92 - top) / ppd, -24, 0) };
}
function setLayer(id, on) {
  if (on) layersOn.add(id); else layersOn.delete(id);
  for (const { b, def } of layerBtns) if (def.id === id) { b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on)); }
  if (!on) for (const d of tour.layers) if (d.with === id) layersOn.delete(d.id);          // what came with it goes with it
  if (on && spotsEl.classList.contains('off')) $('#bar [data-act="spots"]').click();   // all points were hidden
}
function showLayers(on) {
  if (!scene) return;
  buildSpots();
  if (on) aimLayer(); else aim = null;
  dirty = true;
}
// A layer may name the view it opens with (openWith). Pressing the project's logo, or that view's button in the menu,
// opens it; the map's own opening does not. (owner 2026-12-23, later the same day: the hotels and guest apartments come up
// ONLY when their own button is pressed, "in no other case" - so only the supermarket opens with the project, among the
// ordinary labels.) True = the view is already on its way to what was opened.
function pressView(id) {
  const fresh = switching ? [] : (tour.layers || []).filter((def) => def.openWith === id && !layersOn.has(def.id));
  for (const def of fresh) setLayer(def.id, true);
  if (scene && scene.def.id !== id) { goScene(id); return true; }
  if (fresh.length) showLayers(true);
  return fresh.length > 0;
}
function layerText() {
  const l = galLang();
  for (const { b, def } of layerBtns) {
    b.querySelector('span').textContent = def.label[l] || def.label.he;
    b.dir = l === 'he' ? 'rtl' : 'ltr';
  }
  resize();
}
function buildLayers() {
  if (PREVIEW || !tour.layers) return;
  for (const def of tour.layers) {
    if (!def.label) continue;                       // opens with a view, has no button of its own
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'thumb layer'; b.dataset.layer = def.id;
    b.setAttribute('aria-pressed', 'false');
    b.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3.5 18.5V6M3.5 15.500h17v3M20.500 15.500v-2.300a3 3 0 00-3-3H10.500v5.300"/><circle cx="7" cy="11.800" r="1.700"/></svg><span></span>';
    b.addEventListener('click', () => { const on = !layersOn.has(def.id); setLayer(def.id, on); showLayers(on); });
    strip.appendChild(b);
    layerBtns.push({ b, def });
  }
  layerText();
  try {
    if (window.parent !== window) new MutationObserver(layerText).observe(window.parent.document.documentElement, { attributes: true, attributeFilter: ['lang'] });
  } catch (e) { /* another origin: ?lang= only */ }
}
function markThumb() {
  for (const b of strip.children) {
    if (!b.dataset.scene) continue;              // the way back to the tour this one was opened from
    const on = b.dataset.scene === scene.def.id;
    b.classList.toggle('on', on);
    if (on && strip.scrollWidth > strip.clientWidth) strip.scrollTo({ left: b.offsetLeft - strip.clientWidth / 2 + b.offsetWidth / 2 });
  }
}

/* ------------------------------------------------------------------ picture box */
const box = $('#box'), boxImg = $('#boxImg');
let boxAt = 0;
function openBox(src) { boxImg.src = src; box.hidden = false; boxAt = performance.now(); }
function closeBox() { box.hidden = true; boxImg.removeAttribute('src'); }
// A click anywhere closes the picture - on the picture itself too (his ask, 2026-12-07: the vendor's tour closed that
// way, and the picture fills most of the screen, so "outside it" was hard to find). Not in the first moment after it
// opens: on a touch screen the tap that opened it sends its click after the picture is already under the finger.
box.addEventListener('click', () => { if (performance.now() - boxAt > 350) closeBox(); });

/* ------------------------------------------------------------------ input */
const ptrs = new Map();
let drag = null, pinch = null;
const radPerPx = () => 2 * Math.tan(view.fov * DEG / 2) / H;
function onDown(e) {
  if (e.button > 0) return;
  const spot = e.target.closest ? e.target.closest('[data-spot]') : null;
  if (e.target !== cv && !spot) return;
  ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
  lastTouch = performance.now();
  aim = null;
  if (ptrs.size === 1) {
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY, t: performance.now(), moved: false, spot: spot ? spot.dataset.spot : null };
    vel.h = vel.v = 0;
    cv.classList.add('drag');
  } else if (ptrs.size === 2) {
    const [a, b] = [...ptrs.values()];
    pinch = { d: Math.hypot(a.x - b.x, a.y - b.y), fov: view.fov };
    drag = null;
  }
  try { cv.setPointerCapture(e.pointerId); } catch (err) { /* synthetic */ }
  e.preventDefault();
}
function onMove(e) {
  const p = ptrs.get(e.pointerId);
  if (!p) return;
  p.x = e.clientX; p.y = e.clientY;
  lastTouch = performance.now();
  if (pinch && ptrs.size >= 2) {
    const [a, b] = [...ptrs.values()];
    const d = Math.hypot(a.x - b.x, a.y - b.y);
    view.fov = fovTarget = clamp(pinch.fov * pinch.d / Math.max(20, d), fovMin(), fovMax());
    dirty = true;
    return;
  }
  if (!drag || drag.id !== e.pointerId) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y, now = performance.now(), dt = Math.max(1, now - drag.t);
  if (!drag.moved && Math.hypot(e.clientX - drag.sx, e.clientY - drag.sy) < 6) return;
  drag.moved = true;
  const k = radPerPx() / DEG;
  const dh = -dx * k, dv = -dy * k;
  view.h += dh; view.v = clamp(view.v + dv, -90, 90);
  vel.h = clamp(vel.h * 0.4 + (dh / dt) * 0.6, -0.2, 0.2); vel.v = clamp(vel.v * 0.4 + (dv / dt) * 0.6, -0.12, 0.12);   // a throw glides ~30 degrees at most
  drag.x = e.clientX; drag.y = e.clientY; drag.t = now;
  dirty = true;
}
function onUp(e) {
  if (!ptrs.has(e.pointerId)) return;
  ptrs.delete(e.pointerId);
  if (ptrs.size < 2) pinch = null;
  if (drag && drag.id === e.pointerId) {
    if (!drag.moved && drag.spot && e.type === 'pointerup') spotAction(drag.spot);
    if (performance.now() - drag.t > 90) vel.h = vel.v = 0;
    drag = null;
    cv.classList.remove('drag');
  }
}
document.addEventListener('pointerdown', onDown);
document.addEventListener('pointermove', onMove);
document.addEventListener('pointerup', onUp);
document.addEventListener('pointercancel', onUp);
document.addEventListener('wheel', (e) => {
  if (!box.hidden || galOpen() || e.target.closest('#strip')) return;
  e.preventDefault();
  fovTarget = clamp(fovTarget * Math.exp(clamp(e.deltaY, -240, 240) * 0.0014), fovMin(), fovMax());
  lastTouch = performance.now(); dirty = true;
}, { passive: false });
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {                    // closes the picture first; inside the app the next Esc closes the modal
    if (!box.hidden) closeBox();
    else if (EMBED && window.parent !== window) window.parent.postMessage({ type: 'maoz:pano360', action: 'close' }, '*');
    return;
  }
  aim = null;
  const step = view.fov / 9;
  if (e.key === 'ArrowLeft') view.h -= step; else if (e.key === 'ArrowRight') view.h += step;
  else if (e.key === 'ArrowUp') view.v = clamp(view.v - step, -90, 90); else if (e.key === 'ArrowDown') view.v = clamp(view.v + step, -90, 90);
  else if (e.key === '+' || e.key === '=') fovTarget = clamp(fovTarget * 0.85, fovMin(), fovMax());
  else if (e.key === '-') fovTarget = clamp(fovTarget / 0.85, fovMin(), fovMax());
  else return;
  lastTouch = performance.now(); dirty = true;
});
document.addEventListener('contextmenu', (e) => e.preventDefault());

$('#bar').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  const act = b.dataset.act;
  if (act === 'spots') b.classList.toggle('on', spotsEl.classList.toggle('off'));
  else if (act === 'home') { aim = null; view.h = scene.def.view.h; view.v = scene.def.view.v; fovTarget = clamp(scene.def.view.fov, fovMin(), fovMax()); vel.h = vel.v = 0; }
  else if (act === 'zoomin') fovTarget = clamp(fovTarget * 0.75, fovMin(), fovMax());
  else if (act === 'zoomout') fovTarget = clamp(fovTarget / 0.75, fovMin(), fovMax());
  else if (act === 'rotate') { autorotate = !autorotate; b.classList.toggle('on', autorotate); lastTouch = 0; }
  else if (act === 'fs') { if (document.fullscreenElement) document.exitFullscreen(); else if (document.documentElement.requestFullscreen) document.documentElement.requestFullscreen().catch(() => {}); }
  else if (act === 'hide') document.body.classList.add('bare');
  else if (act === 'adr') openAdr();
  dirty = true;
});
$('#show').addEventListener('click', () => document.body.classList.remove('bare'));
$('#boxClose').addEventListener('click', closeBox);
for (const b of document.querySelectorAll('[data-tnav]')) b.addEventListener('click', () => strip.scrollBy({ left: Number(b.dataset.tnav) * strip.clientWidth * 0.7 }));
window.addEventListener('resize', resize);
if (window.ResizeObserver) new ResizeObserver(resize).observe(cv);   // a frame that was laid out while hidden gets its size here
cv.addEventListener('webglcontextlost', (e) => e.preventDefault());
cv.addEventListener('webglcontextrestored', () => { if (initGL() && scene) { scene.tiles.clear(); uploadQueue.length = 0; dirty = true; } });

/* ------------------------------------------------------------------ the project's photo gallery */
// (owner 2026-12-13) a tour may carry hand-written extras (tour-<name>/extras.json). gallery: ONLY while one of its scenes
// is shown (SKYLINE: the Laskaridou view, the project's own), a button "תמונות הפרויקט בביצוע" opens the shared SKYLINE
// gallery (the model page's gallery/sky-gallery.js + media/site/photos.json, paths in the file) full screen: close, arrows,
// keys, swipe (clean: no title, counter or strip - owner 2026-12-15). Language: ?lang=, else the page that frames this one (harbour.html's <html lang>, followed live),
// else Hebrew. Missing files (the public stand-alone site) = no button.
let GAL = null, galBtn = null;
const galOpen = () => !!(window.SkyGallery && window.SkyGallery.isOpen);
function galLang() {
  const q = QP.get('lang');
  if (q === 'en' || q === 'he') return q;
  try { if (window.parent !== window && window.parent.document.documentElement.lang === 'en') return 'en'; } catch (e) { /* another origin */ }
  return 'he';
}
function galText() {
  if (!galBtn) return;
  const l = galLang(), t = (GAL.label && (GAL.label[l] || GAL.label.he)) || '';
  galBtn.querySelector('span').textContent = t; galBtn.setAttribute('aria-label', t);
  galBtn.dir = l === 'he' ? 'rtl' : 'ltr';
  if (window.SkyGallery) window.SkyGallery.setLang(l);
}
function galSync() {
  if (!galBtn || !scene) return;
  const on = (GAL.scenes || []).includes(scene.def.id);
  galBtn.classList.toggle('on', on);
  galBtn.tabIndex = on ? 0 : -1;
  galBtn.setAttribute('aria-hidden', on ? 'false' : 'true');
}
function galSetup(x) {
  if (PREVIEW || !x || !x.gallery || !x.gallery.component || !x.gallery.photos) return;
  GAL = x.gallery;
  const s = document.createElement('script');
  s.src = GAL.component;
  s.onload = () => {
    if (!window.SkyGallery) return;
    window.SkyGallery.preload(GAL.photos).then((ok) => {
      if (!ok) return;
      galBtn = document.createElement('button');
      galBtn.id = 'galBtn'; galBtn.type = 'button'; galBtn.className = 'ui';
      galBtn.innerHTML = '<svg viewBox="0 0 20 20" aria-hidden="true"><rect x="2.6" y="5.2" width="12.4" height="10" rx="1.4"/><path d="M5.4 3h10.6a1.4 1.4 0 0 1 1.4 1.4v8.4"/><path d="M3.4 13.4l3.4-3.3 2.6 2.4 2-1.8 3.2 2.9"/><circle cx="11.6" cy="8.2" r="1.1"/></svg><span></span>';
      galBtn.addEventListener('click', () => {
        autorotate = false; aim = null; vel.h = vel.v = 0;
        const b = document.querySelector('#bar [data-act="rotate"]'); if (b) b.classList.remove('on');
        document.body.classList.add('gal-open');   // the map stays behind the gallery, its labels and buttons hide
        window.SkyGallery.open({ src: GAL.photos, lang: galLang(), title: GAL.title, clean: true, onClose: () => { document.body.classList.remove('gal-open'); dirty = true; } });
      });
      document.body.appendChild(galBtn);
      galText(); galSync();
      try {
        if (window.parent !== window) new MutationObserver(galText).observe(window.parent.document.documentElement, { attributes: true, attributeFilter: ['lang'] });
      } catch (e) { /* another origin: ?lang= only */ }
    });
  };
  document.head.appendChild(s);
}

/* ------------------------------------------------------------------ ADR & occupancy (SKYLINE) */
// (owner 2026-12-14) "ADR ותפוסה" on SKYLINE's map: AirDNA's comp-set the company built for Kallithea. Only on the
// SKYLINE tour, only in the full viewer framed by the app's Kallithea page (?embed=1) - never on THE HARBOUR's tour, the
// small preview tile or the public stand-alone site. In the app (this page is served from maoz-asset://) the app's own
// shell opens it in its in-app browser, where each PC signs in once (src/app/browser.ts, electron/browser.cjs); the
// message carries no address. Anywhere else (the web edition) the click opens AirDNA in a new tab.
const AIRDNA = 'https://app.airdna.co/data/comp-sets/1729033';
const ADR_LABEL = { he: 'ADR ותפוסה', en: 'ADR & occupancy' };
let adrBtn = null;
function adrText() {
  if (!adrBtn) return;
  const l = galLang();
  adrBtn.querySelector('span').textContent = ADR_LABEL[l];
  adrBtn.title = ADR_LABEL[l]; adrBtn.setAttribute('aria-label', ADR_LABEL[l]);
  adrBtn.dir = l === 'he' ? 'rtl' : 'ltr';
}
function openAdr() {
  autorotate = false;
  const r = document.querySelector('#bar [data-act="rotate"]'); if (r) r.classList.remove('on');
  if (location.protocol === 'maoz-asset:') { try { window.top.postMessage({ type: 'maoz-open-airdna' }, '*'); } catch (e) { /* no shell */ } }
  else window.open(AIRDNA, '_blank', 'noopener');
}
if (TOUR === 'skyline' && EMBED === '1' && window.parent !== window) {
  adrBtn = document.createElement('button');
  adrBtn.type = 'button'; adrBtn.className = 'adr'; adrBtn.dataset.act = 'adr';
  adrBtn.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 19.5h16"/><path d="M7 16.5v-4.5M12 16.5V8M17 16.5v-6.5"/><path d="M6.5 8.5l4-3 3 2 4.5-3.5"/></svg><span></span>';
  $('#bar').insertBefore(adrBtn, $('#bar [data-act="hide"]'));
  adrText();
  try {
    new MutationObserver(adrText).observe(window.parent.document.documentElement, { attributes: true, attributeFilter: ['lang'] });
  } catch (e) { /* another origin: ?lang= only */ }
}

/* ------------------------------------------------------------------ loop */
let lastT = performance.now();
function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min(64, now - lastT); lastT = now;
  if (uploadQueue.length) { for (let i = 0; i < UPLOADS_PER_FRAME && uploadQueue.length; i++) upload(uploadQueue.shift()); dirty = true; }
  if (!scene) return;
  if (!drag && !pinch && (Math.abs(vel.h) > 0.0004 || Math.abs(vel.v) > 0.0004)) {          // glide after a throw
    view.h += vel.h * dt; view.v = clamp(view.v + vel.v * dt, -90, 90);
    const k = Math.pow(0.9, dt / 16.7); vel.h *= k; vel.v *= k;
    dirty = true;
  }
  if (aim) {
    const dh = ((aim.h - view.h + 540) % 360) - 180, dv = aim.v - view.v, e = 1 - Math.pow(0.86, dt / 16.7);
    if (Math.abs(dh) < 0.05 && Math.abs(dv) < 0.05) aim = null;
    else { view.h += dh * e; view.v += dv * e; vel.h = vel.v = 0; lastTouch = now; dirty = true; }
  }
  if (Math.abs(fovTarget - view.fov) > 0.01) { view.fov += (fovTarget - view.fov) * (1 - Math.pow(0.78, dt / 16.7)); dirty = true; }
  if (autorotate && !drag && box.hidden && now - lastTouch > 1000) { view.h += 5 * dt / 1000; dirty = true; }
  if (!dirty || galOpen()) return;
  dirty = false;
  if (view.h > 180 || view.h < -180) view.h = ((view.h + 180) % 360 + 360) % 360 - 180;
  render();
  placeSpots();
  drawCompass();
}

/* ------------------------------------------------------------------ start */
window.pano = { view, go: goScene, get scene() { return scene && scene.def.id; }, distance: (id) => { const hs = scene && scene.def.hotspots.find((h) => h.id === id); return hs ? distanceTo(hs) : null; }, get gallery() { return galBtn ? galBtn.classList.contains('on') : null; }, stats: () => ({ tiles: scene ? [...scene.tiles.values()].filter((t) => t.state === 2).length : 0, loads: activeLoads, level: scene ? wantedLevel() : -1 }) };
if (initGL()) {
  fetch(BASE + 'tour.json').then((r) => r.json()).then((t) => {
    tour = t;
    document.title = t.title + ' 360';
    buildThumbs();
    buildLayers();
    buildBack();
    resize();
    const want = location.hash.slice(1);
    goScene(tour.scenes.some((s) => s.id === want) ? want : tour.scenes[0].id);
    requestAnimationFrame(frame);
    if (TOUR) fetch(BASE + 'extras.json').then((r) => (r.ok ? r.json() : null)).then(galSetup).catch(() => {});
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { dirty = true; });
  });
}
})();
