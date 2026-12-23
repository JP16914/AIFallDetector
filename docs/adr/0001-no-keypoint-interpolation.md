# 0001: Missing joints stay missing

Date: 2026-12-23. Status: accepted.

## Context

`resample_clip` drew straight lines across short gaps in a joint's track. Joints are lost most
often during a fall, so the detector was fed movement that nobody observed. The Rust port also
allowed longer gaps than the Python reference.

## Decision

- Each 15 fps row copies the nearest real frame, at most one step (1/15 s) away. A joint unseen
  in that frame is masked until a frame shows it again. `max_gap_s` is gone.
- Shoulders and hips are the essential joints. Losing the face or limbs does not stop detection.
- While both shoulders or both hips are hidden, the label is `Unknown` and the classifier is not
  called. Frames are still processed.
- `Unknown` never cancels a countdown. Only sustained upright evidence does.
- No extra tracking or reconstruction model.

## Consequences

- Speeds are noisier when the camera's frame times do not line up with the 15 fps grid, because
  a row may be up to one step away from its nominal time.
- A fall hidden by furniture or another person can be missed. Measure this on recorded footage
  with obstructions before adding tracking.
- The training window builder must skip windows whose last row has no visible torso, because the
  live classifier never sees them.
