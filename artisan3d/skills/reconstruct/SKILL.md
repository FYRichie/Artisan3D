---
name: reconstruct
description: Start a reconstruction run — the planner takes over from the run's prepared input.
disable-model-invocation: true
---

The run's input (frames, camera poses, enabled stages) was prepared before the session, in
`$OUTPUT_DIR/input.json`. If that file does not exist, report it and stop: there is no run to plan.

Otherwise this is the request you plan the run for:

Reconstruct a photorealistic indoor scene
