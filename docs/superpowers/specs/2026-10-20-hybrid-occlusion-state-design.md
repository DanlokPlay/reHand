# Separate hand presence, finger certainty and held input

The latest physical comparison failed. The user rejects repeating a two-camera
experiment. Keep one source and make no claim that another model will solve
occlusion. Scope is the isolated 04 prototype; preserve main/01/02/03.

Observed defects: 502 raw poses were rejected as fingers_toward_camera and
277 as pose_jump in the captured window. Rejection reset the visual stabilizer
and removed the entire hand. A finger-data timeout also released an already
held button despite a fresh, matching MP palm. Those are application policies,
not proof that the hand was physically opened or absent.

Represent these independently:

* Palm identity/presence authorizes cursor motion and continuity of an existing
  held button. Full palm loss still releases after the existing 320 ms lost_after
  bound; source/identity/epoch changes and pause also release.
* Fresh trustworthy finger observations alone authorize new clicks/down and
  measured opening. Unknown fingers revoke wheel/new actions and cancel pending
  taps, but cannot turn an existing down button into an up event while its palm
  remains tracked. An explicit visible opening completes the normal release.
* Display pose is independent from action permission. Preserve the stabilizer
  through uncertain finger samples; do not initialize it from an uncertain hand.
  Freeze unobserved articulation while optionally following a reliable palm
  orientation. Estimated joints are gray/dashed and explicitly labelled as an
  estimate, never passed to the gesture engine. Do not alternate with MP fingers.

Tradeoff: if opening itself is hidden, the existing grab can persist until an
observable opening, loss of the palm, pause or test closure. This does not solve
unobservable contact. Expose the state in the existing hint instead of claiming
accurate reconstruction. No new thresholds for starting clicks, no new tabs,
no extra cursor smoothing, no new weights/training/downloads.

The FPS counter measures processed 3D results, independently of whether a pose
was accepted for actions. Finger age and action validity stay separate.

Validation: long uncertain fingers with fresh palm keep a grab and cursor,
fresh measured opening releases, palm loss and identity change release, unknown
fingers cannot create clicks/down/wheel, pending taps cancel, estimated bones
remain display-only, stabilizer memory survives rejected articulation, UI marks
estimates, and real-model/window lifecycle smoke uses VirtualMouse. Numerical
replay demonstrates policy changes, not physical accuracy. Do not ask the user
for another camera demonstration in this iteration.
