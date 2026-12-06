// A small walk viewer for one mesh, with the main viewer's controls: drag to look, wheel or pinch to move,
// W A S D to walk, Q or E to go down or up, and a button per input view. pipeline.js imports it for the room mesh.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

export async function walk(stage, viewBox, url, views) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.setClearColor(0x2a2e3d);
  const canvas = renderer.domElement;
  canvas.tabIndex = 0;
  canvas.setAttribute("aria-label", "3D view of the room mesh. Drag to look around, scroll or use the W A S D keys to move.");
  stage.replaceChildren(canvas);

  const scene = new THREE.Scene();
  scene.add((await new GLTFLoader().loadAsync(url)).scene);
  const camera = new THREE.PerspectiveCamera(50, 4 / 3, 0.02, 200);
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const keys = new Set();
  let yaw = 0, pitch = 0, fly = null, dirty = true;

  const pose = (v) => ({ p: new THREE.Vector3(...v.p), q: new THREE.Quaternion(...v.q), fov: THREE.MathUtils.radToDeg(v.fov) });
  function setAngles() {
    const e = new THREE.Euler().setFromQuaternion(camera.quaternion, "YXZ");
    yaw = e.y;
    pitch = e.x;
  }
  function goTo(i, instant) {
    [...viewBox.children].forEach((b, k) => b.setAttribute("aria-pressed", k === i));
    const to = pose(views[i]);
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
  viewBox.replaceChildren(...views.map((_, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = i + 1;
    b.setAttribute("aria-label", `Input view ${i + 1}`);
    b.addEventListener("click", () => goTo(i));
    return b;
  }));

  function resize() {
    const w = stage.clientWidth, h = stage.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    dirty = true;
  }
  new ResizeObserver(resize).observe(stage);
  resize();
  goTo(0, true);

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

  (function frame(now) {
    requestAnimationFrame(frame);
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
      const fwd = new THREE.Vector3(), right = new THREE.Vector3(), move = new THREE.Vector3();
      camera.getWorldDirection(fwd);
      right.crossVectors(fwd, camera.up).normalize();
      if (keys.has("w") || keys.has("arrowup")) move.add(fwd);
      if (keys.has("s") || keys.has("arrowdown")) move.sub(fwd);
      if (keys.has("d") || keys.has("arrowright")) move.add(right);
      if (keys.has("a") || keys.has("arrowleft")) move.sub(right);
      if (keys.has("e")) move.y += 1;
      if (keys.has("q")) move.y -= 1;
      if (move.lengthSq()) { camera.position.addScaledVector(move.normalize(), step); dirty = true; }
    }
    if (dirty) {
      dirty = false;
      renderer.render(scene, camera);
    }
  })(performance.now());
}
