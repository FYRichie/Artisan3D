// The 3D viewer: a reconstructed scene with its lighting baked (website/export_scene.py), walked through in the browser.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { DRACOLoader } from "three/addons/loaders/DRACOLoader.js";
import { FullScreenQuad } from "three/addons/postprocessing/Pass.js";

window.viewerReady = true;      // script.js reports a failed start when this module never ran

const SCENE = "ai_031_006";
const METHOD = "ours";      // the baselines are shown as images in the comparison section; export_scene.py can bake theirs too
const RENDERERS = [
  ["baked", "Baked light, live floor reflections"],
  ["traced", "Path traced in the browser"],
];
const VERT = /* glsl */ `
  varying vec2 vUv;
  varying vec3 vNormal;
  varying vec3 vWorld;
  void main() {
    vUv = uv;
    vNormal = normalize(mat3(modelMatrix) * normal);
    vec4 world = modelMatrix * vec4(position, 1.0);
    vWorld = world.xyz;
    gl_Position = projectionMatrix * viewMatrix * world;
  }`;
const FRAG = /* glsl */ `
  uniform sampler2D albedoMap;
  uniform sampler2D lightMap;
  uniform bool hasLight;
  uniform float lightScale;
  uniform float exposure;
  uniform bool sky;
  // floor reflections: the scene is drawn mirrored about each floor height first, and the floor adds that picture
  uniform sampler2D roughMap;     // G roughness, B metal
  uniform bool hasRough;
  uniform int mirrorPass;              // 0 the picture, 1 a mirrored picture
  uniform float clipY;
  uniform vec3 floorY;
  uniform sampler2D mirror0;
  uniform sampler2D mirror1;
  uniform sampler2D mirror2;
  uniform vec2 resolution;
  uniform float focal;            // the lens, in pixels of the picture
  varying vec2 vUv;
  varying vec3 vNormal;
  varying vec3 vWorld;
  vec3 mirrorAt(int which, vec2 at, float lod) {
    if (which == 0) return textureLod(mirror0, at, lod).rgb;
    if (which == 1) return textureLod(mirror1, at, lod).rgb;
    return textureLod(mirror2, at, lod).rgb;
  }
  void main() {
    if (mirrorPass == 1 && vWorld.y < clipY - 0.005) discard;
    vec3 a = texture2D(albedoMap, vUv).rgb;
    vec3 l = hasLight ? texture2D(lightMap, vUv).rgb * lightScale : vec3(lightScale);
    vec3 c = a * l * exposure;
    if (!sky && mirrorPass == 0 && hasRough) {
      vec3 n = normalize(gl_FrontFacing ? vNormal : -vNormal);
      int which = -1;
      if (n.y > 0.9) {
        if (abs(vWorld.y - floorY.x) < 0.03) which = 0;
        else if (abs(vWorld.y - floorY.y) < 0.03) which = 1;
        else if (abs(vWorld.y - floorY.z) < 0.03) which = 2;
      }
      if (which >= 0) {
        float rough = texture2D(roughMap, vUv).g;
        // how much is reflected: Fresnel, weaker on a rough surface
        float k = 0.04 + (max(1.0 - rough, 0.04) - 0.04) * pow(1.0 - max(dot(n, normalize(cameraPosition - vWorld)), 0.0), 5.0);
        // how blurred: a GGX lobe is about rough^2 radians wide, seen at about half the lens (the mirror target is half size)
        float lod = log2(max(1.0, rough * rough * 0.25 * focal));
        vec2 at = gl_FragCoord.xy / resolution;
        vec2 d = exp2(lod) / resolution;
        vec3 r = 0.25 * (mirrorAt(which, at + d * vec2(1.0, 1.0), lod) + mirrorAt(which, at + d * vec2(-1.0, 1.0), lod)
                       + mirrorAt(which, at + d * vec2(1.0, -1.0), lod) + mirrorAt(which, at + d * vec2(-1.0, -1.0), lod));
        c = c * (1.0 - k) + r * k;
      }
    }
    gl_FragColor = vec4(c, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }`;

const root = document.getElementById("viewer");
const stage = root.querySelector(".viewer-stage");
const status = root.querySelector(".viewer-status");
const startButton = root.querySelector(".viewer-start");
const rendererBox = root.querySelector('[data-role="renderers"]');
const viewBox = root.querySelector('[data-role="views"]');
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

// uniforms every material shares, for the floor reflections
const shared = {
  mirrorPass: { value: 0 }, clipY: { value: 0 }, floorY: { value: new THREE.Vector3(1e9, 1e9, 1e9) },
  mirror0: { value: null }, mirror1: { value: null }, mirror2: { value: null },
  resolution: { value: new THREE.Vector2(1, 1) }, focal: { value: 1000 },
};
const mirrorCamera = new THREE.PerspectiveCamera();
mirrorCamera.matrixAutoUpdate = false;
mirrorCamera.matrixWorldAutoUpdate = false;      // its world matrix is written directly in draw()
const mirrorTargets = [];

let renderer, camera, current = null, viewIndex = 0, dirty = true;
let rendering = "baked", tracer = null, tracing = false;
const loaded = new Map();      // method -> { scene, cameras, materials, meta, floors }
const keys = new Set();
let yaw = 0, pitch = 0, fly = null;

function buttons(box, items, onPick) {
  const list = items.map(([id, label], i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = label;
    b.addEventListener("click", () => onPick(id, i));
    return box.appendChild(b);
  });
  return (active) => list.forEach((b, i) => b.setAttribute("aria-pressed", items[i][0] === active));
}
const markRenderer = buttons(rendererBox, RENDERERS, (id) => setRendering(id));
markRenderer(rendering);

async function load(id) {
  if (loaded.has(id)) return loaded.get(id);
  const base = `assets/scenes/${SCENE}/${id}`;
  const meta = await (await fetch(base + ".json", { cache: "no-cache" })).json();
  const loader = new GLTFLoader();
  loader.setDRACOLoader(new DRACOLoader().setDecoderPath("https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/libs/draco/gltf/"));
  const gltf = await loader.loadAsync(base + ".glb", (e) => {
    if (e.total) status.textContent = `Loading the scene, ${Math.round((100 * e.loaded) / e.total)} %`;
  });
  const materials = [];
  gltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    const src = o.material, isSky = o.name.startsWith("sky");
    o.material = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, side: THREE.DoubleSide,
      uniforms: {
        albedoMap: { value: src.map }, lightMap: { value: src.emissiveMap }, hasLight: { value: !!src.emissiveMap },
        lightScale: { value: isSky ? meta.sky_scale : meta.light_scale },
        exposure: { value: 2 ** meta.exposure }, sky: { value: isSky },
        roughMap: { value: src.roughnessMap }, hasRough: { value: !!src.roughnessMap }, ...shared,
      },
    });
    for (const t of [src.map, src.emissiveMap]) if (t) t.anisotropy = renderer.capabilities.getMaxAnisotropy();
    o.userData.source = src;
    o.frustumCulled = false;
    materials.push(o.material);
  });
  gltf.scene.updateMatrixWorld(true);
  const cameras = meta.cameras.map((name) => gltf.cameras.find((c) => c.name === name || c.parent?.name === name)).filter(Boolean);
  const glow = {};
  for (const g of meta.glow || []) {
    const t = await new THREE.TextureLoader().loadAsync(`assets/scenes/${SCENE}/${g.file}`);
    t.flipY = false;
    t.colorSpace = THREE.SRGBColorSpace;
    glow[g.part] = t;
  }
  const entry = { scene: gltf.scene, cameras, materials, meta, glow, floors: floorHeights(gltf.scene), traced: null };
  loaded.set(id, entry);
  return entry;
}

const MIRRORS = 3;

// Reads a roughness texture at a UV, from a small copy of it.
function roughnessAt(texture) {
  if (!texture?.image) return () => 0.5;
  const N = 512, canvas = document.createElement("canvas");
  canvas.width = canvas.height = N;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(texture.image, 0, 0, N, N);
  const data = ctx.getImageData(0, 0, N, N).data;
  const clamp = (t) => Math.min(N - 1, Math.max(0, Math.floor(t * N)));
  return (u, v) => data[(clamp(v) * N + clamp(u)) * 4 + 1] / 255;
}

// The floors that get a reflection: the heights with the most upward-facing area, each weighted by how glossy it is.
function floorHeights(scene) {
  const bins = new Map();
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), n = new THREE.Vector3();
  scene.traverse((o) => {
    if (!o.isMesh || o.name.startsWith("sky")) return;
    const pos = o.geometry.attributes.position, uv = o.geometry.attributes.uv, index = o.geometry.index;
    const normal = o.geometry.attributes.normal;
    const rough = roughnessAt(o.userData.source?.roughnessMap);
    const count = index ? index.count : pos.count;
    for (let i = 0; i < count; i += 3) {
      const [ia, ib, ic] = index ? [index.getX(i), index.getX(i + 1), index.getX(i + 2)] : [i, i + 1, i + 2];
      a.fromBufferAttribute(pos, ia).applyMatrix4(o.matrixWorld);
      b.fromBufferAttribute(pos, ib).applyMatrix4(o.matrixWorld);
      c.fromBufferAttribute(pos, ic).applyMatrix4(o.matrixWorld);
      n.crossVectors(b.sub(a), c.sub(a));
      const area = n.length() / 2;
      if (area === 0 || Math.abs(n.y) / (2 * area) < 0.98) continue;
      if (normal && normal.getY(ia) + normal.getY(ib) + normal.getY(ic) < 0) continue;      // a ceiling, not a floor
      const key = Math.round((a.y + (b.y + c.y) / 3) / 0.02);      // b and c are now edges from a
      const r = uv ? rough((uv.getX(ia) + uv.getX(ib) + uv.getX(ic)) / 3, (uv.getY(ia) + uv.getY(ib) + uv.getY(ic)) / 3) : 0.5;
      bins.set(key, (bins.get(key) || 0) + area * (1 - r) * (1 - r));
    }
  });
  const ranked = [...bins.entries()].sort((p, q) => q[1] - p[1]);
  const floors = [];
  for (const [key, area] of ranked) {
    if (area < 0.5 || floors.length === MIRRORS) break;
    if (floors.every((h) => Math.abs(h - key * 0.02) > 0.1)) floors.push(key * 0.02);
  }
  return floors;
}

function draw() {
  camera.updateMatrixWorld();
  const floors = current.floors;
  shared.floorY.value.set(floors[0] ?? 1e9, floors[1] ?? 1e9, floors[2] ?? 1e9);
  shared.focal.value = (shared.resolution.value.y * camera.projectionMatrix.elements[5]) / 2;
  shared.mirror0.value = shared.mirror1.value = shared.mirror2.value = null;      // a target is never read while it is drawn into
  shared.mirrorPass.value = 1;
  floors.forEach((h, i) => {
    mirrorCamera.projectionMatrix.copy(camera.projectionMatrix);
    mirrorCamera.projectionMatrixInverse.copy(camera.projectionMatrixInverse);
    mirrorCamera.matrixWorld.set(1, 0, 0, 0, 0, -1, 0, 2 * h, 0, 0, 1, 0, 0, 0, 0, 1).multiply(camera.matrixWorld);
    mirrorCamera.matrixWorldInverse.copy(mirrorCamera.matrixWorld).invert();
    shared.clipY.value = h;
    renderer.setRenderTarget(mirrorTargets[i]);
    renderer.render(current.scene, mirrorCamera);
  });
  renderer.setRenderTarget(null);
  shared.mirrorPass.value = 0;
  shared.mirror0.value = mirrorTargets[0].texture;
  shared.mirror1.value = mirrorTargets[1].texture;
  shared.mirror2.value = mirrorTargets[2].texture;
  renderer.render(current.scene, camera);
}

// ---------- path tracing ----------
// The same file is path traced: the baked albedo, roughness and metal as materials, lit by the sun, the sky and the emitters.

// The sky sphere as an equirectangular map, which is what the path tracer samples.
function skyMap(entry) {
  const sky = entry.scene.getObjectByName("sky");
  const cube = new THREE.WebGLCubeRenderTarget(256, { type: THREE.HalfFloatType });
  const cubeCamera = new THREE.CubeCamera(1, 1000, cube);
  sky.getWorldPosition(cubeCamera.position);
  const others = [];
  entry.scene.traverse((o) => { if (o.isMesh && o !== sky && o.visible) { others.push(o); o.visible = false; } });
  shared.mirrorPass.value = 0;
  shared.mirror0.value = shared.mirror1.value = shared.mirror2.value = null;
  const tone = renderer.toneMapping;
  renderer.toneMapping = THREE.NoToneMapping;
  cubeCamera.update(renderer, entry.scene);
  for (const o of others) o.visible = true;

  const W = 1024, H = 512;
  const flat = new THREE.WebGLRenderTarget(W, H, { type: THREE.FloatType, depthBuffer: false });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
    uniforms: { cube: { value: cube.texture } },
    vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }",
    fragmentShader: `uniform samplerCube cube; varying vec2 vUv;
      void main() {
        float phi = (vUv.x - 0.5) * 6.28318530718, theta = (vUv.y - 0.5) * 3.14159265359;
        gl_FragColor = vec4(textureCube(cube, vec3(cos(theta) * cos(phi), sin(theta), cos(theta) * sin(phi))).rgb, 1.0);
      }`,
  }));
  quad.frustumCulled = false;
  const flatScene = new THREE.Scene().add(quad);
  renderer.setRenderTarget(flat);
  renderer.render(flatScene, new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1));
  const data = new Float32Array(W * H * 4);
  renderer.readRenderTargetPixels(flat, 0, 0, W, H, data);
  renderer.setRenderTarget(null);
  renderer.toneMapping = tone;
  cube.dispose();
  flat.dispose();
  const map = new THREE.DataTexture(data, W, H, THREE.RGBAFormat, THREE.FloatType);
  map.mapping = THREE.EquirectangularReflectionMapping;
  map.minFilter = map.magFilter = THREE.LinearFilter;
  map.wrapS = THREE.RepeatWrapping;
  map.needsUpdate = true;
  return map;
}

function tracedScene(entry) {
  const scene = new THREE.Scene();
  entry.scene.traverse((o) => {
    if (!o.isMesh || o.name.startsWith("sky")) return;
    const src = o.userData.source, glow = entry.glow[o.name];
    const mesh = new THREE.Mesh(o.geometry, new THREE.MeshStandardMaterial({
      map: src.map, roughnessMap: src.roughnessMap, metalnessMap: src.metalnessMap, roughness: 1, metalness: 1, side: THREE.DoubleSide,
      emissiveMap: glow || null, emissive: glow ? 0xffffff : 0x000000, emissiveIntensity: entry.meta.glow_scale || 1,
    }));
    mesh.applyMatrix4(o.matrixWorld);
    scene.add(mesh);
  });
  for (const sun of entry.meta.suns || []) {
    const light = new THREE.DirectionalLight(new THREE.Color().setRGB(...sun.color, THREE.LinearSRGBColorSpace), sun.strength);
    light.position.set(-sun.direction[0], -sun.direction[1], -sun.direction[2]).multiplyScalar(100);
    scene.add(light, light.target);
  }
  scene.environment = scene.background = skyMap(entry);
  scene.updateMatrixWorld(true);
  return scene;
}

async function setRendering(id) {
  rendering = id;
  markRenderer(id);
  tracing = false;
  if (!current) return;
  if (id === "baked") {
    status.hidden = true;
    apply();
    return;
  }
  status.hidden = false;
  status.textContent = "Preparing the path tracer";
  try {
    const { WebGLPathTracer, DenoiseMaterial } = await import("three-gpu-pathtracer");
    await new Promise((done) => setTimeout(done, 30));      // let the status line show before the scene is built
    if (!tracer) {
      tracer = new WebGLPathTracer(renderer);
      tracer.bounces = 6;
      tracer.filterGlossyFactor = 0.5;
      tracer.renderScale = 1 / renderer.getPixelRatio();
      tracer.tiles.set(2, 2);
      tracer.rasterizeScene = false;
      tracer.dynamicLowRes = true;
      tracer.textureSize.set(2048, 2048);
      // While it samples, the picture is shown as it is. The last sample is shown through an edge-keeping blur.
      const denoise = new FullScreenQuad(new DenoiseMaterial({
        map: null, blending: THREE.CustomBlending, premultipliedAlpha: renderer.getContextAttributes().premultipliedAlpha,
      }));
      tracer.renderToCanvasCallback = (target, renderer, quad) => {
        const done = tracer.samples >= MAX_SAMPLES, m = denoise.material;
        m.sigma = 3;
        m.threshold = 0.08;
        m.kSigma = 1;
        m.opacity = quad.material.opacity;
        m.map = target.texture;
        const autoClear = renderer.autoClear;
        renderer.autoClear = false;
        (done ? denoise : quad).render(renderer);
        renderer.autoClear = autoClear;
      };
    }
    if (!current.traced) current.traced = tracedScene(current);
    tracer.setScene(current.traced, camera);
    if (rendering !== "traced") return;
    tracing = true;
    dirty = true;
  } catch (err) {
    console.error(err);
    status.textContent = `The path tracer could not start (${err.message}). The baked view is shown.`;
    rendering = "baked";
    markRenderer("baked");
    apply();
  }
}

const MAX_SAMPLES = 128;
function trace() {
  if (dirty) {
    dirty = false;
    tracer.updateCamera();
  }
  if (tracer.samples < MAX_SAMPLES) {
    tracer.renderSample();
    status.textContent = tracer.samples < MAX_SAMPLES
      ? `Path tracing, ${Math.floor(tracer.samples)} of ${MAX_SAMPLES} samples`
      : `Path traced with ${MAX_SAMPLES} samples, denoised`;
  }
}

function apply() {
  if (!current) return;
  // the viewer applies the scene's own view transform
  renderer.toneMapping = current.meta.view_transform === "AgX" ? THREE.AgXToneMapping : THREE.NoToneMapping;
  for (const m of current.materials) m.needsUpdate = true;
  dirty = true;
}

function pose(i) {
  const c = current.cameras[i];
  const p = new THREE.Vector3(), q = new THREE.Quaternion();
  c.getWorldPosition(p);
  c.getWorldQuaternion(q);
  return { p, q, fov: c.fov };
}

function setAngles() {
  const e = new THREE.Euler().setFromQuaternion(camera.quaternion, "YXZ");
  yaw = e.y;
  pitch = e.x;
}

function goTo(i, instant) {
  viewIndex = i;
  [...viewBox.children].forEach((b, k) => b.setAttribute("aria-pressed", k === i));
  const to = pose(i);
  if (instant || still) {
    camera.position.copy(to.p);
    camera.quaternion.copy(to.q);
    camera.fov = to.fov;
    camera.updateProjectionMatrix();
    setAngles();
    fly = null;
  } else {
    fly = { t0: performance.now(), p: camera.position.clone(), q: camera.quaternion.clone(), fov: camera.fov, to };
  }
  dirty = true;
}

// One button per input view. Before the scene is open, a button opens it at that view.
function viewButtons(count) {
  viewBox.replaceChildren();
  for (let i = 0; i < count; i++) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = i + 1;
    b.setAttribute("aria-label", `Input view ${i + 1}`);
    b.setAttribute("aria-pressed", i === viewIndex);
    b.addEventListener("click", () => {
      if (current) return goTo(i);
      viewIndex = i;
      [...viewBox.children].forEach((x, k) => x.setAttribute("aria-pressed", k === i));
      if (startButton.isConnected) startButton.click();
    });
    viewBox.appendChild(b);
  }
}
fetch(`assets/scenes/${SCENE}/${METHOD}.json`, { cache: "no-cache" }).then((r) => r.json()).then((meta) => { if (!current) viewButtons(meta.cameras.length); });

async function show(id) {
  status.hidden = false;
  status.textContent = "Loading the scene";
  try {
    const entry = await load(id);
    current = entry;
    viewButtons(entry.cameras.length);
    goTo(Math.min(viewIndex, entry.cameras.length - 1), true);
    apply();
    status.hidden = true;
    if (rendering === "traced") setRendering("traced");
  } catch (err) {
    status.textContent = "The scene could not be loaded. Reload the page to try again.";
    console.error(err);
  }
}

function resize() {
  const w = stage.clientWidth, h = stage.clientHeight;
  renderer.setSize(w, h, false);
  renderer.getDrawingBufferSize(shared.resolution.value);
  for (const t of mirrorTargets) t.setSize(Math.ceil(shared.resolution.value.x / 2), Math.ceil(shared.resolution.value.y / 2));
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  dirty = true;
}

function frame(now) {
  requestAnimationFrame(frame);
  if (!current) return;
  if (fly) {
    const k = Math.min(1, (now - fly.t0) / 700), s = k * k * (3 - 2 * k);
    camera.position.lerpVectors(fly.p, fly.to.p, s);
    camera.quaternion.slerpQuaternions(fly.q, fly.to.q, s);
    camera.fov = fly.fov + (fly.to.fov - fly.fov) * s;
    camera.updateProjectionMatrix();
    if (k === 1) { fly = null; setAngles(); }
    dirty = true;
  } else if (keys.size) {
    const step = 0.035 * (keys.has("shift") ? 3 : 1);
    const fwd = new THREE.Vector3(), right = new THREE.Vector3();
    camera.getWorldDirection(fwd);
    right.crossVectors(fwd, camera.up).normalize();
    const move = new THREE.Vector3();
    if (keys.has("w") || keys.has("arrowup")) move.add(fwd);
    if (keys.has("s") || keys.has("arrowdown")) move.sub(fwd);
    if (keys.has("d") || keys.has("arrowright")) move.add(right);
    if (keys.has("a") || keys.has("arrowleft")) move.sub(right);
    if (keys.has("e")) move.y += 1;
    if (keys.has("q")) move.y -= 1;
    if (move.lengthSq()) { camera.position.addScaledVector(move.normalize(), step); dirty = true; }
  }
  if (tracing) trace();
  else if (dirty) {
    dirty = false;
    draw();
  }
}

function look(dx, dy) {
  fly = null;
  const k = (camera.fov * Math.PI) / 180 / stage.clientHeight;
  yaw += dx * k;
  pitch = Math.max(-1.5, Math.min(1.5, pitch + dy * k));
  camera.quaternion.setFromEuler(new THREE.Euler(pitch, yaw, 0, "YXZ"));
  dirty = true;
}

function dolly(amount) {
  fly = null;
  const fwd = new THREE.Vector3();
  camera.getWorldDirection(fwd);
  camera.position.addScaledVector(fwd, amount);
  dirty = true;
}

function controls(canvas) {
  const touches = new Map();
  let pinch = 0;
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    touches.set(e.pointerId, [e.clientX, e.clientY]);
    canvas.focus({ preventScroll: true });
  });
  canvas.addEventListener("pointermove", (e) => {
    const last = touches.get(e.pointerId);
    if (!last) return;
    touches.set(e.pointerId, [e.clientX, e.clientY]);
    if (touches.size === 1) look(e.clientX - last[0], e.clientY - last[1]);
    else if (touches.size === 2) {
      const [a, b] = [...touches.values()];
      const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
      if (pinch) dolly((d - pinch) * 0.01);
      pinch = d;
    }
  });
  const end = (e) => { touches.delete(e.pointerId); pinch = 0; };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
  canvas.addEventListener("wheel", (e) => { e.preventDefault(); dolly(-e.deltaY * 0.002); }, { passive: false });
  const MOVE = ["w", "a", "s", "d", "q", "e", "arrowup", "arrowdown", "arrowleft", "arrowright", "shift"];
  canvas.addEventListener("keydown", (e) => {
    const k = e.key.toLowerCase();
    if (MOVE.includes(k)) { keys.add(k); fly = null; if (k.startsWith("arrow")) e.preventDefault(); }
  });
  canvas.addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));
  canvas.addEventListener("blur", () => keys.clear());
}

startButton.addEventListener("click", () => {
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true });
  } catch {
    status.hidden = false;
    status.textContent = "This browser cannot show 3D scenes (WebGL is off).";
    startButton.hidden = true;
    return;
  }
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.domElement.tabIndex = 0;
  renderer.domElement.setAttribute("aria-label", "3D view of the reconstructed scene. Drag to look around, scroll or use the W A S D keys to move.");
  camera = new THREE.PerspectiveCamera(50, 4 / 3, 0.05, 1000);
  for (let i = 0; i < MIRRORS; i++) {
    mirrorTargets.push(new THREE.WebGLRenderTarget(2, 2, {
      type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter,
    }));
  }
  stage.querySelector(".viewer-poster").remove();
  startButton.remove();
  stage.prepend(renderer.domElement);
  root.classList.add("is-live");
  controls(renderer.domElement);
  new ResizeObserver(resize).observe(stage);
  resize();
  requestAnimationFrame(frame);
  show(METHOD);
});
