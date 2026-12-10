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

// ---------- before / after comparisons ----------
const METHODS = [
  ["ours", "Artisan3D (ours)"],
  ["litereality", "LiteReality-Agent"],
  ["claude", "Claude + BlenderMCP"],
  ["iif", "IIF"],
  ["iris", "IRIS"],
];

function compare(rootId, { rows, methods, left, src }) {
  const root = document.getElementById(rootId);
  const box = root.querySelector(".cmp");
  const [imRight, imLeft] = box.querySelectorAll("img");
  const tagLeft = box.querySelector(".cmp-tag-left"), tagRight = box.querySelector(".cmp-tag-right");
  const range = box.querySelector(".cmp-range");
  const rowBox = root.querySelector('[data-role="rows"]'), methodBox = root.querySelector('[data-role="methods"]');
  const viewBox = root.querySelector('[data-role="views"]');      // only where a row has several views
  let row = rows[0], method = methods[0][0], view = 0;

  const button = (label, onClick) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = label;
    b.addEventListener("click", onClick);
    return b;
  };
  const rowButtons = rows.map((r) => rowBox.appendChild(button(r.label, () => { row = r; draw(); })));
  const methodButtons = methods.map(([id, label]) => methodBox.appendChild(button(label, () => { method = id; draw(); })));
  const viewButtons = viewBox ? rows[0].views.map((_, i) => viewBox.appendChild(button(i + 1, () => { view = i; draw(); }))) : [];

  function draw() {
    // a row lists its methods (per view when it has views), or the ones it lacks
    const has = (id) => (row.views ? row.views[view].includes(id) : !(row.missing || []).includes(id) && (id !== "gt" || row.gt));
    if (!has(method)) method = methods[0][0];
    rowButtons.forEach((b, i) => b.setAttribute("aria-pressed", rows[i] === row));
    viewButtons.forEach((b, i) => b.setAttribute("aria-pressed", i === view));
    methodButtons.forEach((b, i) => {
      b.disabled = !has(methods[i][0]);
      b.setAttribute("aria-pressed", methods[i][0] === method);
    });
    const name = methods.find(([id]) => id === method)[1];
    imLeft.src = src(row, left.id, view);
    imLeft.alt = `${left.label}: ${row.label}`;
    imRight.src = src(row, method, view);
    imRight.alt = `${name}: ${row.label}`;
    tagLeft.textContent = left.label;
    tagRight.textContent = name;
  }
  range.addEventListener("input", () => box.style.setProperty("--pos", range.value + "%"));
  draw();
}

const EDIT_FILE = { claude: "blendermcp" };
const EDIT_ID = { blendermcp: "claude" };      // the figures' file names say blendermcp
fetch("assets/rerender/index.json", { cache: "no-cache" }).then((r) => r.json()).then((scenes) => compare("cmp-recon", {
  rows: scenes.map((s) => ({ ...s, views: s.views.map((v) => v.map((m) => EDIT_ID[m] || m)) })),
  methods: METHODS,
  left: { id: "gt", label: "Ground truth" },
  src: (row, m, view) => `assets/rerender/${row.id}_${view}_${EDIT_FILE[m] || m}.webp`,
}));

compare("cmp-edits", {
  rows: [
    { id: "material_real", label: "Material, real scene: the floor becomes dark grey stone tiles" },
    { id: "lighting_real", label: "Lighting, real scene: the room at sunrise" },
    { id: "material_synthetic", label: "Material, synthetic scene: the dining table becomes clear glass", gt: true },
    { id: "lighting_synthetic", label: "Lighting, synthetic scene: later in the day, the sun has moved", gt: true },
  ],
  methods: [...METHODS, ["gt", "Ground-truth edit"]],
  left: { id: "original", label: "Before the edit" },
  src: (row, m) => `assets/edits/${row.id}_${EDIT_FILE[m] || m}.webp`,
});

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
