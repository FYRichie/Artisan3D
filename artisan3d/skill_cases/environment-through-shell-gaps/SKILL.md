---
name: environment-through-shell-gaps
description: "Texture, Lighting, Background: a strip of blocky multicolour noise along a window's frame or under a blind in a render under the solved light, staying put when the light moves — paint in a unit's albedo, or the environment map seen through part of a cut hole the placed window does not fill."
---

# A colour strip by a window that stays put

Ambiguity: geometry-lighting · Status: held in background_rework (reveal_1, window_1); reveal_2 and reveal_5 never traced

## Symptom
In a render under the solved light, often of a reveal, blocky multicolour noise runs in a strip along a window's frame or under its blind, and stays put when the light moves.

## Readings
- **Albedo**: the unit alone shows it.
- **Environment through a gap** (geometry): camera rays leave through a cut hole larger than its window and return the environment map; the gap, not the light, fixes the place.

Staying put separates albedo from shading, not from what lies outside. Under the default instruction ("rebuild the room the frames show, so renders from the input cameras reproduce the photographs") the strip is error where the frames show a rail or wall.

## Operations
From the camera that showed it, render the unit alone (everything else hidden from render, a plain world light, transparent film), then the whole scene under the solved light.
Absent from the unit alone and outside its silhouette (the unit-alone render's alpha): environment through a gap.
In your report: "the strip on <id> by <window> is absent from the unit alone: it is what lies past the unit", with both renders.

When background is dispatched for it: where the frames show rail or wall, close the part of the hole the window leaves open (cut to the window's `outline_region` outline, not past it).

## Check
The unit-alone render shows no strip; the full render puts it outside the unit's silhouette. Once recut, rail or wall shows there.

## When it does not apply
- On the unit alone too: albedo (`select_region`, `fill_region`).
- Filling the window's open pane: the view out, as the frames show it.
- On chrome, changing when the light moves: a reflection.

## Seen in
- ai_001_001 / background_rework — reveal_1: first read as albedo ("they stay in the same place in the moved render"); the unit-alone renders showed none; held.
- ai_001_001 / background_rework — window_1: lighting filed the strip "on the top rail under the blind" to texture (f-0047), resolved as the environment "seen through gaps in the shell"; held, unlinked to background's open f-0040 ("about 0.1 m is still unmodelled" between window top and blind).
- ai_001_001 / background_rework — reveal_2, reveal_5: rainbow patches beside both, never traced; not held.
