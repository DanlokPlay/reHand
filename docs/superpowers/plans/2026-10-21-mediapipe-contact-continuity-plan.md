# Implementation plan

The preceding design and the user's latest instruction authorize this iteration.

1. Preserve affected source files and the previous binary; record hashes.
2. Add a worker-owned source-frame region transform and test inverse XYZ,
   constant padding, bounds, source changes, and expiration.
3. Integrate original-frame submission and cancellation without extra inference
   or additional queues. Check existing worker and application lifecycle tests.
4. Add a held-drag contact evidence guard, preserve drag on unavailable fingers
   for the MediaPipe backend, and permit its fresh palm to move the pointer.
5. Make the clipped-wrist anchor use visible palm support, preserve raw gesture
   geometry, and clip skeleton drawing to the camera image. Update hints/help.
6. Run focused and full regressions, real-model input/latency comparison and
   source UI smoke. Repair failures before building.
7. Build a staged EXE, verify embedded sources/model/runtime, run the packaged
   no-input smoke, promote it to dist, and document measured limits.
