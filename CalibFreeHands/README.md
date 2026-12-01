# CalibFreeHands

CalibFreeHands is a Windows-oriented research desktop prototype for estimating and inspecting camera-space hand reconstruction results. The PySide6 application processes queued media with the configured calibration and reconstruction backends; model inference is not silently faked.

Milestone C-1 Fix Pass has been manually approved in the Windows GUI.

## Setup

Use a Python 3.10+ project-local environment and install the optional GUI/test dependencies:

```powershell
python -m pip install -e ".[gui,test]"
```

For an isolated Windows setup:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[gui,test]"
```

For project-local FFmpeg, install the optional media extra instead of relying on a system FFmpeg installation:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[gui,test,media]"
```

Run:

```powershell
.\scripts\run_windows.ps1
```

Click **Open...** to open the Windows Common Item Dialog. Select supported files or choose **Select Current Folder** to add supported media directly inside the current folder; folder discovery is non-recursive. The dialog starts in the last input location. If the native dialog cannot be initialized, the app shows a warning before opening its Qt fallback picker. Queue items can be removed or cleared without deleting source files, and **Start Processing** runs the queue sequentially. A single successful media item opens its result viewer automatically; a multi-item batch does not open viewers automatically.

The effective output folder is shown in the main window, defaults to `Documents/CalibFreeHands`, and can be changed with **Browse...**. The selected folder persists between launches. Successful configurations are saved as one `.cfh` result bundle per source/model pair. Each bundle contains `result.npz` and `metadata.json`; source media is referenced by path and SHA256, never embedded. Intermediate session, calibration, raw-pose and preview files stay in a temporary working directory and are removed after processing.

Use **View Results...** to open one or more `.cfh` files. A single file opens the result viewer; multiple files open the Overlay/Split comparison viewer only when their source SHA256 values match. Historical canonical `results.npz` and `session.json` loading APIs remain available for development, while raw-pose NPZ files are rejected with a readable message. Automatic preview generation is disabled; the audio preference remains stored for future explicit preview export.

FFmpeg is required for video decoding. Provide it either through a Windows system installation with `ffmpeg` on `PATH`, or through the optional project-local `imageio-ffmpeg` runtime. `ffprobe` is recommended, but is not required for decoding: when available, the app uses source frame timestamps; when unavailable, decoding continues with sequential timestamps calculated as `frame_index / frame_rate` when a frame rate is known. Without `ffprobe`, timestamps for variable-frame-rate (VFR) media may be less accurate.

## Capture, HandCalib and processing in one program

The window has two pages (same design as the phone app: dark surfaces, green = start/ok, red = recording/stop; the Theme switch keeps Light and System):

- **Capture**: live camera picture of the phone (streamed over SRT to a MediaMTX receiver that the page starts and stops itself), the phone QR code (opens by itself; the app scans it and streams) or of the PC's own camera (see below), the calibration videos and the work video. Right of the controls is the **record** (RECORDINGS): the saved takes laid out like a Windows Explorer window in the details view: columns Name, Date modified, Type, Size; a work is a folder ("File folder") and its videos (`checkerboard.mp4`, `calibration.mp4`, `work_01.mp4`, ...) are the files under it, sizes in KB. Click a header to sort (newest first to begin with); double-click a video to play it or a folder to open it; the right button offers the same. Kept in `captures/history.json`.
  - **Calibration method** (tick one or both, saved): **Checkerboard calibration** and **Hand calibration**. Whatever is ticked, AnyCalib and GeoCalib are computed as well, to compare.
    1. **Checkerboard video**: the 8x8 checkerboard (7x7 inner corners; **Show the checkerboard** opens the board page of `HandCalib/benchmark` to put it on a screen) is shown to the camera and tilted slowly for 20 seconds. The page searches the board in the live picture (`cv2.findChessboardCornersSB`, the same call the calibration uses) and says when it is found. `HandCalib/benchmark/calibrator.py` in checkerboard mode then estimates the focal length from the video (every third picture): a real checkerboard calibration, checked in the tests against a synthetic camera of known focal length (3 % tolerance).
    2. **Hand video** (plate spinning, see "The hand guide" below). `calibrator.py` in hand mode returns the focal length in pixels (the numbers the benchmark scores). A failure (hand or board found in too few pictures, ...) is explained and the take can be recorded again.
    3. **AnyCalib and GeoCalib** look at 8 evenly spaced pictures of the hand video (the same video HandCalib uses; when the hand is not ticked: of the work video) and the median of their focal lengths is carried along. They run in this process, on the GPU when there is one, else on the CPU. A failure of one of them does not stop the others.
    While they are estimated, a **loading bar with the percentage is drawn on the live picture** (under the big instruction, with what is running), and a row per video (CHECKERBOARD VIDEO, HAND VIDEO, WORK VIDEO) shows the focal length found. AnyCalib and GeoCalib have no row: their focal lengths appear on the Process page next to the others (a failure of one is said in the message).
  - **Work video**: recorded after the calibration. Stopping it queues the video on the Process page with **one Manual Focal row per focal length** (Hand calibration, Checkerboard, AnyCalib, GeoCalib) and starts processing; the result viewer shows the results side by side. "Process automatically" can be switched off.
  - **Work name** (optional): the text becomes the folder name `<output folder>/captures/<name>/`; empty means the date and time of the session's first take. A name typed after the calibration videos were shot renames their folder when the work video starts (unless that name is taken already). The takes are `checkerboard.mp4`, `calibration.mp4` (the hand video) and `work_01.mp4`, `work_02.mp4`, ... (H.264 video only, about 1 MB per second). The focal lengths are reused for further work videos of the session until **Recalibrate**, which also starts a new session folder.
  - While a take runs, the phone's exposure and focus are locked and released again. The phone app shows no clock; the take's time is on the PC.
- **Process**: queue, models and results, as before; a progress bar with the percentage of the whole run (the pose reconstruction is the long stage) next to the status line.

### The hand guide (MediaPipe)

The hand video is shot with the "plate spinning" motion of `data/TalkFile_handcalib_guide.html`: the right hand, palm to the camera, fingers up, tilted by 30 degrees while the side that comes towards the camera goes round: top, right, bottom, left. The page does not play a film; it shows the guide hand (a silhouette without joint keypoints, same hand model as the HTML) over the live picture and **checks the live hand with MediaPipe Hands** (CPU, about 5 ms a picture, so no GPU is needed on the shooting PC):

1. **Wait / hold**: the hand has to look like the guide's first picture: about 55 % of the picture height from wrist to middle fingertip (44-66 %, never below a third of the short side), in the middle, palm to the camera. The big text says what to change (closer, further, to the middle, turn the palm, "That is your left hand: use the right hand", "That is the back of the hand: show the palm"). Right or left hand comes from MediaPipe's handedness label (voted over the last pictures), palm or back from the side of the cross product of the landmarks: the back of a left hand has the outline of a right palm, so the shape alone cannot tell them apart. When it fits and keeps still, a **countdown of 3 seconds** is drawn on the picture (ring and number); it restarts when the hand leaves or moves. Then **the recording starts by itself**. (The button starts it at once and the steps begin immediately.)
2. **Four steps**, one per direction: the guide hand glides to the tilt of the step and then swings back and forth to that side (no direction is written: the movement, the brighter near side and the dashed outline of the flat hand show it); the program checks that the live hand leans towards that side (at least 14 degrees, within 45 degrees of the direction) for 0.6 s, a step lasts at least 4 s, then the next direction is shown. The recording itself **starts with 2 seconds of keeping the hand still** (the guide hand does not move either, a ring counts the seconds), so a clip is at least 2 + 4 x 4 = 18 s. Four round markers at the left of the picture show done / current / to do and how long the right tilt has been kept.
3. After the fourth step **the recording stops by itself** and the estimates start.

The tilt is measured from the hand's own still pose (the mean palm normal of the hold), because no hand is exactly flat. It comes from MediaPipe's picture landmarks, not its world landmarks: on the recorded videos in `data/` the world landmarks lean to the same side for a tilt to the left and to the right, so "right" never appeared; the picture landmarks gave all four directions in 25-40 % of the tilted pictures of the plate-spinning videos (nod: top/bottom, twinkle: left/right). The instruction is a large bold text on a dark band at the top of the picture (amber while something has to be done, green when the hand is right, red when the hand is lost). Without MediaPipe (`pip install mediapipe==0.10.21 --no-deps`, see Environments) the guide is off, the page says so, and recording by hand works as before; **Hand guide** in the controls switches it off too.

The checkerboard step and the other steps show the same kind of band ("Show the checkerboard to the camera", "Press Start work recording when you are ready", ...).

Guide logic is in `capture/guide.py` (pure, tested), tracking in `capture/handtrack.py`, drawing in `capture/guide_view.py`.

### PC camera instead of the phone

The **Camera source** box on the Capture page switches between **Phone (QR)** and **PC camera**. With the PC camera a **camera box** (and **Refresh**) lists the webcams of the PC; the live view, both takes, HandCalib and the hand-over to processing work exactly as with the phone. The phone's receiver is not started while the PC camera is the source.

- The camera is opened once (OpenCV / DirectShow, 1920x1080 at 30 fps requested, MJPEG; the real size and rate are shown) and stays open between takes, so a take starts and ends at once. If the camera cannot do 1080p the video has the size it delivers; use the same camera and settings for the calibration and the work video.
- While a take runs, **focus, exposure and white balance are fixed** at what the camera had chosen (autofocus off; exposure and white balance switched to manual at their current values) and given back afterwards, like the phone's AE/AF lock. White balance is included because otherwise the colours keep drifting during the take, e.g. when the hand enters the picture. Verified on a Logitech StreamCam by reading the DirectShow controls: all three change from Auto to Manual without a jump and stay constant; on that camera the automatic exposure works through the gain, which is frozen with it. Whether another camera accepts this depends on its driver; the page says when it did not (focus/exposure) and names white balance only when it was locked too. A webcam that keeps refocusing changes its focal length between the two videos.
- Takes are H.264 `.mp4` (about 8 Mbit/s, 1 MB/s, video only) with a **constant frame rate**; a picture is held until the next one arrives, so a webcam in dim light (fewer than 30 pictures per second) still gives a file as long as the real take. `<take>.intervals.csv` lists the real arrival times (the gaps are where pictures were held).
- **A focal length belongs to one camera.** Changing the source or the camera forgets every focal length found (all methods) and asks for new calibration videos.
- Needs `ffmpeg` (camera list, encoding) on `PATH`; the camera list is DirectShow, i.e. Windows. Close other programs that use the camera (video calls, ...), it can only be opened once.

The receiver code is `../streaming_test/pc` (see its README for the phone side); this program imports it, so there is one copy. It needs `PyYAML` and `segno` (`pip install -e ".[capture]"`) and `ffmpeg`.

### Several focal lengths of one video

Add a row with **+ Add** for every focal length (Calibration = Manual Focal, a different focal in each row) and press **Start Processing**: the reconstruction runs once and every row gets its own result file (`<video>__Manual-Focal-<f>px__<model>.cfh`); the viewer then shows all of them side by side (Overlay / Split). If some of these files exist already (the video was processed before), the **Collision = Ask** setting asks before anything runs: **Skip existing** (default; only the new focal lengths are computed and the old results of the same video open in the viewer together with the new ones), **Keep both (rename)** or **Overwrite**, or **Cancel**. The answer applies to this run only; Collision = Overwrite / Auto rename / Skip decides in advance without asking.

### Server and client (a demo without a GPU)

The program also comes as two programs, for a place where the computer with the camera has no GPU. The **server** runs on the GPU computer (the project room's PC); the **client** is the program with the camera, the hand guide, the record list and the result viewer, started on the other computer. Everything heavy goes over the network: the focal length estimates (HandCalib, checkerboard, AnyCalib, GeoCalib) and the processing (hand reconstruction). The client sends the video, the server works on it and the finished `.cfh` files come back and open in the client's viewer. Nothing about the one-program version (`python -m calibfreehands.app`) changes.

```
server (GPU PC):   .\run_server.ps1                      (= python -m calibfreehands.server)
client (any PC):   .\run_client.ps1 -Server <address> -Token <token>      (or double-click run_client.bat)
```

`run_client.ps1` **checks what the client needs and installs what is missing**, then starts (first run: a few hundred MB from the internet, no administrator rights; later runs start at once): Python 3.10-3.12 (installed with winget for this user when there is none), a private environment `.venv_client` with `requirements-client.txt` (and MediaPipe for the hand guide, `requirements-client-guide.txt`, optional), ffmpeg + ffprobe (downloaded into `.tools\ffmpeg` when they are not on the PATH) and the MediaMTX receiver for the phone. `run_client.bat` is the same for computers where PowerShell scripts are blocked by the execution policy. `-SetupOnly` installs/checks without starting, `-Reinstall` installs the packages again, `-Check` only tests the connection. The whole repository has to be on the computer (the capture page uses `streaming_test\pc`), not only `CalibFreeHands`. The server keeps using the full environment of the one-program version (`.venv` with the models); `run_server.ps1` does not install anything.

- **Server** (`calibfreehands.server`, also `cfh-server`): no window. It prints its addresses and a random **access token** when it starts, and the exact client command; `--token T` sets one, `--no-token` switches it off (then anybody on the network can use the GPU). Options: `--port` (8765), `--host`, `--data-dir` (where videos and results are kept, default `~/.calibfreehands/server`), `--handcalib-python`, `--max-upload-mb`, `--keep-hours`. It needs this program's environment with the models (WiLoR, AnyCalib, GeoCalib, HandCalib's `.venv_bench`) exactly as the one-program version does; the first request loads the models. Open the port in the firewall (Windows asks the first time).
- **Client** (`calibfreehands.client`, also `cfh-client`): the same window as the one-program version with a **SERVER** line in the status card (the GPU of the server, `NOT CONNECTED` in red when it cannot be reached; it checks every few seconds). The address and token are remembered; without `--server` the last one is used, or the program asks. `--check` only tests the connection and exits. The client needs no GPU and no HandCalib environment; it needs the viewer (PySide6 with OpenGL) and, for the guide, MediaPipe.
- **What goes where**: the capture page's estimates (hand, checkerboard, AnyCalib, GeoCalib) are four small jobs on the same video; the Process page's run is one job with every focal length of the queue. The video is sent once (it is known by its SHA-256, so the second job uses the copy on the server) and checked on arrival. Result files are written on the client exactly where the one-program version writes them, with the same names and the same Collision setting (the client decides; the server only produces); inside them the source video is the client's path, so the viewer plays the client's file.
- **Queue**: the server runs one job at a time (one GPU), the others wait in the order they came. Cancelling in the client cancels the job on the server. A failure on the server is shown in the client with the server's own message. Finished jobs and videos are deleted after some hours.
- **Network**: plain HTTP with an access token, meant for a trusted network (the demo room's LAN or a hotspot); it is not encrypted. The protocol is in `src/calibfreehands/remote/protocol.py` (HTTP + JSON, the video and the results as raw bytes); the transport uses the standard library only.
- **Tests**: `tests/test_remote.py` starts the real server and the real client on localhost (real HTTP, queue, packaging and windows); only the GPU work is replaced by fixed numbers and a tiny synthetic reconstruction.

### Language

The **Language** box on the Process page (English / 한국어) translates the application at once, no restart: both pages, buttons, the items of the Theme / Collision / Sampling / Aggregate boxes, status and capture messages, and the **result viewer** (menus, buttons, tool tips, the frame line, detached windows, the per-joint error table; viewers that are already open follow the switch). The choice is saved. The translations are in `src/calibfreehands/app/i18n.py` (`KO` for fixed texts, `_RULES` for messages with numbers or names); a text without an entry stays English, so a new string can be added later without breaking anything.

Not translated: preset and model names (they are part of the result file names), the error metric names in the viewer (MPJPE, PA-MPVPE, ... — abbreviations, the same as in the CSV/JSON exports) and the names of the results, the HUD value lines, and error texts of libraries. The viewer is translated only when a window is built or its menus are rebuilt, never in the per-frame update (the "Frame n / m" line is the one exception: it is translated when set, and is free in English).

### Environments

HandCalib needs OpenCV 5 + numpy 2 (the benchmark environment `.venv_bench` in the repository root), this program needs numpy 1.x for torch. Measured on the same video: OpenCV 4.10 gives the same focal within 0.02 % but its `cv2.calibrateCamera` takes 52 s instead of 0.1 s per 200 frames. So the focal estimate runs in a **separate Python process of `.venv_bench`** (`calibfreehands.handcalib`); the CUDA DLL directories of that environment are put on `PATH` automatically (without them onnxruntime-gpu silently falls back to the CPU). Another interpreter can be set with `handcalib_python` in the settings. The same process runs the checkerboard estimate (checkerboard mode needs no GPU model).

Two more packages are used in **this** environment, installed so that numpy 1.x and torch 2.1 stay as they are: MediaPipe for the hand guide (`pip install mediapipe==0.10.21 --no-deps` plus `absl-py flatbuffers protobuf==4.25.9 sounddevice attrs`; newer MediaPipe wants numpy 2) and GeoCalib (`pip install git+https://github.com/cvg/GeoCalib --no-deps` plus `kornia==0.7.3 kornia_rs==0.1.5 --no-deps`; newer kornia does not run on torch 2.1). GeoCalib downloads its weights (about 110 MB) on first use, so the first run needs internet; they are cached afterwards. Without MediaPipe the guide is off, without GeoCalib its row says so; nothing else changes.

### Memory

Videos are no longer decoded into memory (a 20 s 1080p clip would need 3.7 GB, a minute 11 GB). `calibfreehands.media.frames.VideoFrameSource` knows the frame numbers, times and size up front and decodes the video again for every processing pass; the peak memory of two full passes over 801 frames of 1080p video is 46 MB.

## Data contract

The `.cfh` bundle preserves canonical NPZ numeric arrays and the original `run.json` provenance inside `metadata.json`. Missing keypoints are represented by `NaN` and a separate `detected` mask. The intended coordinate responsibility is camera space only: X image-right, Y image-down, Z camera-forward, origin at the optical center, units in metres. This prototype does not claim ground-truth accuracy or world/robot coordinates.

AnyCalib and original pretrained WiLoR adapters, FFmpeg decoding, result viewer, exports, and the QThread-backed processing boundary are implemented. Full raw-media inference remains dependent on the separately licensed MANO model files.

## Model assets

The original WiLoR project documents `wilor_final.ckpt` and `detector.pt` under `pretrained_models/`; its published setup targets Python 3.10, PyTorch 2.0.0, and CUDA 11.7. MANO files must be obtained from the MANO website under its own terms. The repository's `anyhand_wilor.ckpt` is not the original WiLoR checkpoint.

AnyCalib's official package supports Python 3.10+ and downloads its selected pretrained model through its documented torch/Hugging Face mechanism. No checkpoint is copied into this repository.

The application uses the original WiLoR checkpoint at `../WiLoR/pretrained_models/wilor_final.ckpt`, detector at `../WiLoR/pretrained_models/detector.pt`, and the existing original config at `../models/model_config_wilor_original.yaml`. WiLoR's loader expects the licensed `mano_data/MANO_RIGHT.pkl` and `mano_data/MANO_LEFT.pkl` files relative to the repository root; the setup script intentionally does not download them.

## Model selection and presets

The packaged `src/calibfreehands/app/model_config.json` lists the built-in model and preset definitions. The built-in `Original` preset selects Original AnyCalib, Original WiLoR, all-frame focal sampling, and median focal aggregation. The GUI can show HandCalib and AnyHand WiLoR, but keeps them unavailable: HandCalib has no confirmed app runtime adapter, and the legacy AnyHand WiLoR checkpoint is not present or integrated with this app. User presets are stored as validated JSON under Qt's `AppConfigLocation`; **Import Preset...** and **Export Preset...** use portable `.cfhpreset` files. The selector distinguishes Built-in, User, and Custom (unsaved) configurations. **Set as default** is separate from saving a named preset and stores the startup configuration in Qt settings; theme, language, and output directory are not included in portable presets. Unknown saved IDs fall back to `Original`.

Each processing run can contain explicitly added comparison configurations. Rows may reuse the same calibration or reconstruction model; the pipeline runs each unique calibration and raw pose model once, then applies the selected focal before packaging one canonical `.cfh` file per configuration. Internal `session.json`, calibration metadata, reusable raw-pose NPZ files, per-configuration NPZ/run JSON, and previews are created only in a temporary workspace. Raw pose geometry is retained before focal correction; camera translation depth is rescaled as `tz_new = tz_source * f_target / f_source`, while x/y translation is unchanged. Manual Focal accepts a focal length in pixels for comparison and includes that specified focal in its result filename; it does not represent ground-truth 3D.

The comparison viewer supports multiple same-source results in Overlay or an adaptive Split grid that retains the source media. Reference, metric selection, per-frame Left/Right metric values, confidence display, configuration colors, mesh opacity, and optional single-candidate error vectors are runtime controls over loaded arrays; they do not rerun inference or change saved results. Detach All opens a synchronized view over the same arrays. CSV and JSON metric exports use the currently selected Reference. These are reference differences, not ground-truth errors. Protocol-pending metrics stay unavailable until their evaluation protocol is verified.

To prepare the publicly downloadable original WiLoR checkpoint and detector in the repository's expected external `WiLoR/pretrained_models/` directory:

```powershell
.\scripts\setup_model_assets.ps1
```

This script does not download MANO assets and does not modify the protected source directories. MANO requires the user's own official account/license action.

## CalibFreeHands desktop application

The desktop app lives in `CalibFreeHands/` and includes a unified saved-result Viewer. Single-result mode prioritizes source media and one 3D result without comparison-only metrics; comparison mode shows same-source results with selected metrics in viewport overlays and per-joint details on demand. See `CalibFreeHands/UX_RESULT_SPEC.md` for the result-viewer contract.
