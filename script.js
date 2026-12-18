// Links for the release. A link left empty shows as "coming soon".
const LINKS = {
  arxiv: "https://arxiv.org/abs/2612.14445",
  code: "https://github.com/FYRichie/Artisan3D",
};

for (const a of document.querySelectorAll("[data-link]")) {
  const url = LINKS[a.dataset.link];
  if (url) a.href = url;
  else { a.classList.add("is-soon"); a.setAttribute("aria-disabled", "true"); }
}

// ---------- image comparisons ----------
const METHODS = [
  ["ours", "Artisan3D (ours)"],
  ["litereality", "LiteReality-Agent"],
  ["blendermcp", "Claude + BlenderMCP"],
  ["iif", "IIF"],
  ["iris", "IRIS"],
];

function button(label, onClick) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = label;
  b.addEventListener("click", onClick);
  return b;
}

// One image with its label. set(label, src, why): without src the tile says why it is empty.
function tile(box) {
  const a = document.createElement("a");
  a.className = "tile";
  a.target = "_blank";
  a.rel = "noopener";
  a.innerHTML = '<img alt=""><span class="tile-tag"></span><span class="tile-note"></span>';
  box.appendChild(a);
  const [img, tag, note] = a.children;
  return (label, src, why, alt) => {
    a.classList.toggle("is-empty", !src);
    a.classList.toggle("is-ours", label === METHODS[0][1]);
    tag.textContent = label;
    note.textContent = src ? "" : why;
    img.alt = src ? alt : "";
    if (src) { a.href = src; img.src = src; }
    else { a.removeAttribute("href"); img.removeAttribute("src"); }
  };
}

fetch("assets/rerender/index.json", { cache: "no-cache" }).then((r) => r.json()).then((scenes) => {
  const root = document.getElementById("cmp-recon");
  const rowBox = root.querySelector('[data-role="rows"]'), viewBox = root.querySelector('[data-role="views"]');
  const shown = [["gt", "Ground truth"], ...METHODS];
  const tiles = shown.map(() => tile(root.querySelector('[data-role="tiles"]')));
  let scene = scenes[0], view = 0;
  const sceneButtons = scenes.map((s) => rowBox.appendChild(button(s.label, () => { scene = s; draw(); })));
  const viewButtons = scenes[0].views.map((_, i) => viewBox.appendChild(button(i + 1, () => { view = i; draw(); })));

  function draw() {
    sceneButtons.forEach((b, i) => b.setAttribute("aria-pressed", scenes[i] === scene));
    viewButtons.forEach((b, i) => b.setAttribute("aria-pressed", i === view));
    shown.forEach(([id, label], i) => tiles[i](
      label, scene.views[view].includes(id) && `assets/rerender/${scene.id}_${view}_${id}.webp`,
      "No result", `${label}: ${scene.label}, test view ${view + 1}`));
  }
  draw();
});

{
  // real: a photograph, no ground truth after the edit.
  const rows = [
    { id: "material_real", label: "Material, real scene: the floor becomes dark grey stone tiles", real: true },
    { id: "lighting_real", label: "Lighting, real scene: the room at sunrise", real: true },
    { id: "material_synthetic", label: "Material, synthetic scene: the dining table becomes clear glass" },
    { id: "lighting_synthetic", label: "Lighting, synthetic scene: later in the day, the sun has moved" },
  ];
  const root = document.getElementById("cmp-edits");
  const rowBox = root.querySelector('[data-role="rows"]'), methodBox = root.querySelector('[data-role="methods"]');
  const tiles = [0, 1, 2, 3].map(() => tile(root.querySelector('[data-role="tiles"]')));
  let row = rows[0], method = METHODS[0];
  const rowButtons = rows.map((r) => rowBox.appendChild(button(r.label, () => { row = r; draw(); })));
  const methodButtons = METHODS.map((m) => methodBox.appendChild(button(m[1], () => { method = m; draw(); })));

  function draw() {
    rowButtons.forEach((b, i) => b.setAttribute("aria-pressed", rows[i] === row));
    methodButtons.forEach((b, i) => b.setAttribute("aria-pressed", METHODS[i] === method));
    const [id, name] = method, at = `assets/edits/${row.id}`, truth = row.real ? "Photograph" : "Ground truth";
    tiles[0](truth, `${at}_original.webp`, "", `${truth} before the edit: ${row.label}`);
    tiles[1]("Ground truth", !row.real && `${at}_gt.webp`, "A real scene has no ground truth after the edit",
      `Ground truth after the edit: ${row.label}`);
    tiles[2](name, `${at}_${id}_before.webp`, "", `${name} before the edit: ${row.label}`);
    tiles[3](name, `${at}_${id}.webp`, "", `${name} after the edit: ${row.label}`);
  }
  draw();
}

// ---------- the 3D viewer could not start ----------
// viewer.js is a module. A browser does not run it when the page is opened as a file, or when its libraries fail to load.
document.querySelector(".viewer-start").addEventListener("click", () => {
  if (window.viewerReady) return;
  const status = document.querySelector(".viewer-status");
  status.hidden = false;
  status.textContent = location.protocol === "file:"
    ? "The 3D scene needs a web server. Run \"python3 -m http.server\" in the website folder and open http://localhost:8000."
    : "The 3D viewer could not start. Check the connection and reload the page.";
});

// ---------- BibTeX ----------
const copy = document.getElementById("copy-bib");
copy.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(document.getElementById("bib").textContent);
    copy.textContent = "Copied BibTeX";
  } catch {
    copy.textContent = "Copy failed, select the text instead";
  }
  setTimeout(() => (copy.textContent = "Copy BibTeX"), 2000);
});
