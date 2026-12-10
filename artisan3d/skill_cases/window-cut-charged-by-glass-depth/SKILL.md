---
name: window-cut-charged-by-glass-depth
description: "Background: at a window the frames' depth stops at the glass while the colour shows sky or trees, and a cut reads as more depth error — the reveal back is solid wall, or a pane (left out of the window object) with the opening cut behind it."
---

# A window cut charged by the glass's depth

Ambiguity: geometry-material · Status: procedure not yet proven in a run — background_rework's holes follow sash-only meshes.

## Symptom
In the reveal, depth stops at the glass; the colour shows sky or trees. Rendered without the window object, a cut room is far deeper than the input over the opening, so the cut reads as a depth regression.

## Readings
- **Wall (geometry):** a wall at the depth's plane.
- **Glass (material):** a pane; depth records the glass, colour what is behind.

Through glass, the scene shifts against the frame between views; a picture stays fixed. The window object is built without its pane (`artisan3d:object-3d`), the hole belongs to the room: over the pane a render hits nothing, so those pixels leave the depth comparison (it counts pixels valid in both) instead of reading as error.

## Operations
Background:
1. Project the placed window onto its wall: `outline_region.project("<window>", "<wall>")`.
2. Recess the reveal to the window's plane where the frames show one (a `reveal_<n>` part).
3. Cut the hole: Solidify the outline past both faces of the back wall, Boolean Difference (Exact), move the flat outline into `openings`; `export_room.export()`.
4. Read the depth error with the window object shown: low over its frame and bars, the open pane out of the comparison.

No `recessed_in` window row, or the glass taken for room: in your report, "glass on <wall> with no recessed_in window row to cut to".
When object_3d is dispatched for it: frame, sash and bars are one `recessed_in` object, the pane open.

## Check
`openings.json` has ONE `window` per window, on its wall, `plane_value` the back plane. Depth rendered with the `objects` collection hidden: no hit (NaN) over the whole opening, as large as the glass in the RGB; with the window shown, depth `compare.py` low over its frame and bars, the pane still no hit. When the run's instruction needs the opening, an uncut window is background's work.

## When it does not apply
- A mirror shows the room reversed: never cut.
- The hole stops under a roller blind: `artisan3d:blind-read-as-the-window-back`.

## Seen in
- ai_001_001 / refined_geometry — window A: reveal to the glass (0.943 → 0.997), cut rolled back; not held.
- ai_001_001 / gating_completeness — window_1: placed-mesh hole rolled back (0.983 → 0.964); not held.
- ai_001_001 / background_rework — window, window_1: holes stood, smaller than the glass (sash-only meshes, f-0040); not held.
