# MediaPipe hand control: rotation, finger occlusion and frame edges

The user approved continuing from version 02 and requested implementation. The
working root already contains that MediaPipe base plus the documented phone and
partial-palm fixes. Preserve the 01/02 snapshots and both 03/04 experiments.

The primary outcome is cursor/click/drag usability. Full 3D reconstruction is not
required. Keep the existing gestures, click timing, UI, cursor mapping and model
weights. Do not reintroduce the rejected IMAGE-every-frame mode, trained landmark
profile, WiLoR, extra cursor smoothing, or a second camera.

## Chosen changes

1. Retain original image detail until the MediaPipe worker. Full-frame acquisition
   remains bounded to width 640. Following a valid hand, run the single VIDEO
   inference on a generously padded, size-stabilized region from the original
   image. Map image XYZ back to the physical source frame; keep world XYZ and
   handedness unchanged. Padding never constitutes visibility outside that frame.
   A missing result, expired observation, source-size change or cancellation
   returns to full-frame acquisition. There is still only one pending frame and
   one inference call per processed frame. This is an input-quality experiment,
   not a guarantee that MediaPipe recovers hidden fingers.
2. Recognize contacts using the existing measurements and thresholds. For an
   existing drag only, weak depth-only separation while the tips still overlap
   in the image becomes unknown evidence rather than an immediate release.
   Clearly visible opening and large sustained depth separation still release.
   No inferred/remembered fingertip may start a new click or drag.
3. While a fresh supported palm remains visible, unknown/clipped fingers preserve
   an existing down button and allow palm motion. They cancel an unfinished tap
   and prohibit new presses/wheel. Complete palm loss retains the 320 ms release
   bound; pause, reconfiguration and close release immediately. Hidden opening
   may require visibly reopening the fingers or pausing: this tradeoff must be
   shown in the hint and documentation.
4. When only the wrist is clipped, derive its control anchor from the current
   visible knuckles and the most recent measured wrist-to-knuckle offset. The
   inferred anchor is for movement only; raw finger evidence remains unchanged.
   Retain/draw supported partial-hand results, clipping drawing to the video.

## Validation and delivery

Baseline: 714 tests pass before changes. Add regressions for coordinate and depth
mapping, real frame edges, high-resolution input preservation, region expiry and
cancellation, single-call/latest-frame scheduling, drag motion during finger loss,
visible/hidden release, no clicks from unknown evidence, pause/loss release, and
clipped-wrist anchoring. Keep the existing rotation/depth/short double-tap replays.

Use official/public images for a real-model throughput and crop smoke comparison;
no new user images/video are saved. Report those tests separately from physical
gesture accuracy, which requires the user's comparison. Build and verify a new
main EXE, preserving the previous EXE and source files in a dated archive. Run
the packaged smoke without system mouse input. Leave the program paused if opened.
