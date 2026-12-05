# EdgeCloud Face Login Android Client

This module is the Android side of the distributed implementation.

## Requirements

- Android Studio with Android SDK 35
- A physical Android device or emulator with a camera
- Edge and Cloud Docker nodes on the same LAN

Open the `android` directory in Android Studio and run the `app` configuration.
The current repository does not include a Gradle wrapper, so Android Studio's
configured Gradle distribution should be used for the first sync.

## Runtime behavior

- CameraX supplies the preview and five quality signals are collapsed into
  `IMAGE CONFIDENCE`.
- At or below 70, both `LOGIN` and `REGISTER` are disabled and display
  `LOW_CONFIDENCE`.
- Registration captures five front-facing frames. The UI shows only the generic
  progress labels `CAPTURE 1/5` through `CAPTURE 5/5`; it does not ask the user
  to turn, tilt, or raise their face.
- DQN and DDQN load the exported `65 -> 128 -> 128 -> 3` ONNX policy only when
  selected. Other strategy choices use their own local policy implementation.
- Login is locked while processing and has a 120-second total timeout.
- Edge/Cloud are discovered with Android NSD when the Docker nodes advertise
  `_edgecloud._tcp`; manual URLs are available in the scenario drawer.
- `LOCAL` CPU is read from Android `/proc/stat`. Edge and Cloud CPU values come
  from `psutil` inside their node servers and are returned as
  `cpu_usage_percent`; the scenario drawer's CPU value remains a simulation
  control and is reported separately as `configured_cpu_percent`. The UI always
  displays the measured CPU; after a manual scenario is saved, policies may use
  the configured value as a simulated decision input without overwriting the
  measured telemetry.

## Live detection cost control

The preview and the detector are deliberately separated:

- Preview remains camera-native for a smooth live view.
- The analysis stream is requested at approximately `320 x 320`.
- A `16 x 12` luma signature checks motion before waking ML Kit.
- No-face idle search is approximately `1 FPS`.
- Moving faces can increase detection to approximately `5-10 FPS`.
- A stable tracked face falls back to approximately `3 FPS`.
- The last face box is velocity-predicted and refreshed every preview frame
  between detector runs, reducing visible tracking lag without full detection
  on every frame.
- Sharpness and brightness are measured inside the face ROI instead of the full frame.
- Face embedding and identity matching are not continuous; they start only after
  `LOGIN` or `REGISTER`.

The HUD exposes the current detector mode and measured detector FPS so a
BlueStacks or physical-device test can verify that the preview is still live
while detector work is being skipped.

The included `buffalo_sc_w600k_mbf.onnx` is used for Local inference. Edge and
Cloud load their configured InsightFace pack inside their Docker image.
