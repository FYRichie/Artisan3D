// "How it works": the pipeline figure with its parts, each shown with real records of one run (assets/pipeline/data.json).
(async function () {
  const root = document.getElementById("pipe");
  const $ = (sel, from = root) => from.querySelector(sel);
  const $$ = (sel, from = root) => [...from.querySelectorAll(sel)];
  const STAGE = { object_3d: "Object 3D", background: "Background", transformation: "Transformation", texture: "Texture", lighting: "Lighting" };
  const words = (id) => id.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
  const el = (tag, attrs = {}, html = "") => Object.assign(document.createElement(tag), attrs, html ? { innerHTML: html } : {});
  const press = (list, on) => list.forEach((b) => b.setAttribute("aria-pressed", b === on));

  // ---------- the parts ----------
  function select(part) {
    $$(".pipe-spot").forEach((b) => b.classList.toggle("is-on", b.dataset.part === part));
    $$(".pipe-tabs button").forEach((b) => b.setAttribute("aria-selected", b.dataset.part === part));
    $$(".pipe-panel").forEach((p) => (p.hidden = p.dataset.part !== part));
    if (part === "outputs") showOutput(currentOutput);
  }
  $$(".pipe-spot, .pipe-tabs button").forEach((b) => b.addEventListener("click", () => select(b.dataset.part)));

  let data;
  try {
    data = await (await fetch("assets/pipeline/data.json", { cache: "no-cache" })).json();
  } catch {
    $(".pipe-tabs").after(el("p", { className: "caption" }, "The details of each part need the page to be opened through a web server."));
    return;
  }

  // ---------- adaptive planning ----------
  data.calls.forEach((stage, i) => {
    const li = el("li", { textContent: i + 1, title: `Call ${i + 1}: ${STAGE[stage]}` });
    li.dataset.stage = stage;
    li.setAttribute("aria-label", `Call ${i + 1}: ${STAGE[stage]}`);
    $("#pipe-calls").appendChild(li);
  });

  // ---------- skills ----------
  const skillButtons = $$("[data-skills]");
  function showSkills(kind) {
    press(skillButtons, skillButtons.find((b) => b.dataset.skills === kind));
    const folder = kind === "stage_skills" ? "skills" : "skill_cases";
    $("#pipe-skills").replaceChildren(...data[kind].map((name) => el("li", { textContent: `${folder}/${name}/SKILL.md` })));
  }
  skillButtons.forEach((b) => b.addEventListener("click", () => showSkills(b.dataset.skills)));
  showSkills("stage_skills");

  // ---------- verification ----------
  const v = data.verification, f = (x, n) => x.toFixed(n);
  const shot = (src, label) => `<figure><img src="${src}" loading="lazy" alt="${label}"><figcaption>${label}</figcaption></figure>`;
  const rows = Object.entries(v.photometric.views).map(([name, m], i) =>
    `<tr><td>View ${i + 1}</td><td>${f(m.psnr, 2)}</td><td>${f(m.ssim, 3)}</td><td>${f(m.lpips, 3)}</td></tr>`).join("");
  const mean = v.photometric.mean;
  $("#pipe-report").innerHTML = `
    <div class="report-block report-wide">
      <h3>Photometric report ${v.photometric.n}, after a ${STAGE[v.photometric.after]} call</h3>
      <div class="report-images">
        ${shot("assets/build/input.webp", "Input view 1")}
        ${shot("assets/pipeline/verify_render.webp", "Render")}
        ${shot("assets/pipeline/verify_rgb.webp", "Rendering error")}
      </div>
      <table><thead><tr><th>Input view</th><th>PSNR</th><th>SSIM</th><th>LPIPS</th></tr></thead>
      <tbody>${rows}<tr><td>Mean</td><td>${f(mean.psnr, 2)}</td><td>${f(mean.ssim, 3)}</td><td>${f(mean.lpips, 3)}</td></tr></tbody></table>
    </div>
    <div class="report-block">
      <h3>Geometry report ${v.geometry.n}, after a ${STAGE[v.geometry.after]} call</h3>
      <div class="report-images">
        ${shot("assets/pipeline/verify_depth.webp", "Depth error, view 1")}
        ${shot("assets/pipeline/verify_normal.webp", "Normal error, view 1")}
      </div>
      <dl>
        <dt>Depth, absolute relative error</dt><dd>${f(v.geometry.depth.abs_rel, 3)}</dd>
        <dt>Depth, share within 1.25 times</dt><dd>${f(v.geometry.depth.delta1, 3)}</dd>
        <dt>Normal, median angle</dt><dd>${f(v.geometry.normal.median_angle_deg, 1)}°</dd>
        <dt>Normal, share within 11.25°</dt><dd>${f(v.geometry.normal.within_11_25, 3)}</dd>
      </dl>
    </div>
    <div class="report-block">
      <h3>The judge, on view 1</h3>
      <blockquote></blockquote>
      <p class="report-note">The judge is a separate vision-language model that knows nothing of the run. It sees the input view (left) beside the render (right) and describes the regions that differ.</p>
    </div>`;
  $("#pipe-report blockquote").textContent = v.photometric.judge;

  // ---------- stage outputs ----------
  const outputButtons = $$("[data-output]").filter((b) => b.tagName === "BUTTON");
  let currentOutput = "objects", viewerScript = null;
  function modelViewer(box, src, extra = "") {
    // model-viewer is loaded only when a mesh is first shown
    viewerScript ||= document.head.appendChild(el("script", { type: "module", src: "https://cdn.jsdelivr.net/npm/@google/model-viewer@4.0.0/dist/model-viewer.min.js" }));
    box.innerHTML = `<model-viewer src="${src}" camera-controls touch-action="pan-y" interaction-prompt="none" shadow-intensity="0" environment-image="neutral" ${extra} alt="3D model"></model-viewer>`;
  }
  function showOutput(name) {
    currentOutput = name;
    press(outputButtons, outputButtons.find((b) => b.dataset.output === name));
    $$(".output").forEach((o) => (o.hidden = o.dataset.output !== name));
    if (name === "objects" && !$("#pipe-object").firstChild) showObject(data.objects[0]);
    if (name === "room" && !$("#pipe-room").firstChild) {
      // the walk viewer is a module: it needs the page served over http and WebGL
      $("#pipe-room").textContent = "Loading the room";
      import("./walk.js?v=1")
        .then(({ walk }) => walk($("#pipe-room"), $("#pipe-room-views"), "assets/pipeline/room.glb?v=2", data.room_views))
        .catch((err) => { $("#pipe-room").textContent = `The room could not be shown (${err.message}).`; console.error(err); });
    }
  }
  outputButtons.forEach((b) => b.addEventListener("click", () => showOutput(b.dataset.output)));

  const objectButtons = data.objects.map((name) => {
    const b = $("#pipe-objects").appendChild(el("button", { type: "button", textContent: words(name) }));
    b.addEventListener("click", () => showObject(name));
    return b;
  });
  function showObject(name) {
    press(objectButtons, objectButtons[data.objects.indexOf(name)]);
    modelViewer($("#pipe-object"), `assets/pipeline/object_${name}.glb?v=3`);
  }

  // texture maps, zoomable
  const zoom = $("#pipe-zoom"), zoomImg = $("img", zoom);
  let unit = data.units[0], map = data.maps[0], s = 1, x = 0, y = 0;
  function place() {
    const r = zoom.getBoundingClientRect(), mx = ((s - 1) * r.width) / 2, my = ((s - 1) * r.height) / 2;
    x = Math.max(-mx, Math.min(mx, x));
    y = Math.max(-my, Math.min(my, y));
    zoomImg.style.transform = `translate(${x}px, ${y}px) scale(${s})`;
  }
  function scaleAt(k, cx = 0, cy = 0) {
    const next = Math.max(1, Math.min(16, s * k));
    x = cx - ((cx - x) * next) / s;
    y = cy - ((cy - y) * next) / s;
    s = next;
    place();
  }
  const unitButtons = data.units.map((u) => {
    const b = $("#pipe-units").appendChild(el("button", { type: "button", textContent: words(u) }));
    b.addEventListener("click", () => { unit = u; showMap(); });
    return b;
  });
  const mapButtons = data.maps.map((m) => {
    const b = $("#pipe-maps").appendChild(el("button", { type: "button", textContent: words(m) }));
    b.addEventListener("click", () => { map = m; showMap(); });
    return b;
  });
  function showMap() {
    press(unitButtons, unitButtons[data.units.indexOf(unit)]);
    press(mapButtons, mapButtons[data.maps.indexOf(map)]);
    zoomImg.src = `assets/pipeline/map_${unit}_${map}.webp`;
    zoomImg.alt = `${words(map)} map of ${words(unit).toLowerCase()}`;
    s = 1; x = y = 0;
    place();
  }
  showMap();
  zoom.addEventListener("wheel", (e) => {
    e.preventDefault();
    const r = zoom.getBoundingClientRect();
    scaleAt(Math.exp(-e.deltaY * 0.0025), e.clientX - r.left - r.width / 2, e.clientY - r.top - r.height / 2);
  }, { passive: false });
  const fingers = new Map();
  let spread = 0;
  zoom.addEventListener("pointerdown", (e) => { zoom.setPointerCapture(e.pointerId); fingers.set(e.pointerId, [e.clientX, e.clientY]); });
  zoom.addEventListener("pointermove", (e) => {
    const last = fingers.get(e.pointerId);
    if (!last) return;
    fingers.set(e.pointerId, [e.clientX, e.clientY]);
    if (fingers.size === 1) { x += e.clientX - last[0]; y += e.clientY - last[1]; place(); }
    else if (fingers.size === 2) {
      const [a, b] = [...fingers.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
      if (spread) scaleAt(d / spread);
      spread = d;
    }
  });
  const lift = (e) => { fingers.delete(e.pointerId); spread = 0; };
  zoom.addEventListener("pointerup", lift);
  zoom.addEventListener("pointercancel", lift);
  zoom.addEventListener("dblclick", () => { s = 1; x = y = 0; place(); });
  zoom.addEventListener("keydown", (e) => {
    const step = { ArrowLeft: [40, 0], ArrowRight: [-40, 0], ArrowUp: [0, 40], ArrowDown: [0, -40] }[e.key];
    if (step) { x += step[0]; y += step[1]; place(); e.preventDefault(); }
    else if (e.key === "+" || e.key === "=") scaleAt(1.3);
    else if (e.key === "-") scaleAt(1 / 1.3);
    else if (e.key === "0") { s = 1; x = y = 0; place(); }
  });

  // lighting: each source alone, then all together
  const LIGHTS = [["lamp", "Floor lamp alone"], ["sun", "Sun alone"], ["env", "Environment map alone"], ["final", "All together"]];
  const lightButtons = LIGHTS.map(([id, label]) => {
    const b = $("#pipe-lights").appendChild(el("button", { type: "button", textContent: label }));
    b.addEventListener("click", () => showLight(id));
    return b;
  });
  function showLight(id) {
    press(lightButtons, lightButtons[LIGHTS.findIndex((l) => l[0] === id)]);
    $("#pipe-light").src = `assets/build/${id}.webp`;
    $("#pipe-light").alt = `The scene rendered with the ${LIGHTS.find((l) => l[0] === id)[1].toLowerCase()}`;
  }
  showLight("final");
  $("#pipe-sun").textContent = `The sun, at ${data.sun.elevation_deg.toFixed(0)}° above the horizon with an irradiance of ${data.sun.irradiance} W/m². The floor lamp, an emitter. An environment map, which lights the room through the windows.`;

  // ?part=verification or ?part=outputs&output=textures opens the page on that part
  const query = new URLSearchParams(location.search);
  if (outputButtons.some((b) => b.dataset.output === query.get("output"))) currentOutput = query.get("output");
  select($$(".pipe-panel").some((x) => x.dataset.part === query.get("part")) ? query.get("part") : "planning");
})();
