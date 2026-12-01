"""Where the hand is, how large it is and how it is tilted: MediaPipe Hands on the live pictures.

MediaPipe gives 21 landmarks per hand in the picture (x, y in 0..1, z relative to the wrist in the scale of x).
The palm is the plane of wrist, index knuckle and little-finger knuckle; its normal says which way the palm looks:

  * ``tilt``      angle between the normal and the camera axis (0 = palm straight to the camera);
  * ``direction`` image angle of the side that is tilted *towards* the camera (the plate-spinning direction).

For a right hand with the palm to the camera the cross product of (index - wrist) and (little - wrist) points to the
camera. The *back of a left hand* has exactly the same outline (the same cross product), so the shape alone cannot
tell the two apart: MediaPipe's handedness label (which it takes from the look of the hand, palm lines or knuckles)
decides which hand it is, and the cross product then says whether the palm or the back faces the camera. On the
recorded right-hand videos the label said "right" (MediaPipe names the hand as seen in a mirror, so on a normal
picture it is the other word) in every frame, and on their mirror images "left".

MediaPipe's *world* landmarks were tried first and rejected: on the recorded hand videos (``data/``) their normal
leans to the same side for a tilt to the left and one to the right (monocular depth sign ambiguity), so "right"
never appeared. The picture landmarks tell the two apart (nod: top/bottom, twinkle: left/right, plate spinning: all
four directions, each in 25-40 % of the tilted frames).

``observation_from_landmarks`` is pure numpy so that it can be tested without MediaPipe; ``HandTracker`` needs it.

The pictures arrive as small RGB frames (640 px wide) from the live view, whatever the source: the phone's stream
or the PC camera. MediaPipe runs on the CPU (about 5 ms per picture), so the client PC needs no GPU for the guide.
"""

from __future__ import annotations

import math
import time

import numpy as np

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from .guide import Observation

WRIST, INDEX_MCP, MIDDLE_TIP, PINKY_MCP = 0, 5, 12, 17
FRONTAL_DEGREES = 6.0  # below this the tilt has no direction


def available() -> bool:
    """Is MediaPipe installed in this environment?"""
    try:
        import mediapipe
        mediapipe.solutions.hands.Hands  # the part the tracker uses: a half-installed MediaPipe imports without it
    except Exception:  # noqa: BLE001 - a broken install is as good as none: the guide is then off
        return False
    return True


def palm_normal(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """Unit normal of the palm plane (x right, y down, z away from the camera) from the 21x3 picture landmarks.
    x and y are scaled to pixels and z like x, which is how MediaPipe defines it."""
    scaled = landmarks * (width, height, width)
    normal = np.cross(scaled[INDEX_MCP] - scaled[WRIST], scaled[PINKY_MCP] - scaled[WRIST])
    length = float(np.linalg.norm(normal))
    return normal / length if length > 1e-9 else np.array([0.0, 0.0, -1.0])


def observation_from_landmarks(landmarks: np.ndarray, width: int, height: int, t: float = 0.0,
                               normal: np.ndarray | None = None, right: bool = True) -> Observation:
    """An :class:`Observation` from 21x3 picture landmarks (x, y in 0..1 of the picture, z like x).
    ``right`` says which hand it is (from the handedness label); with it the cross product's side tells whether the
    palm or the back of the hand is seen."""
    raw = palm_normal(landmarks, width, height)
    palm = (float(raw[2]) < 0) == right  # right hand: palm when the normal points to the camera; left hand: back
    normal = raw if normal is None else normal
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(normal[2])))))
    direction = None
    if tilt >= FRONTAL_DEGREES:
        # the side that comes towards the camera is opposite to the normal's own lean in x and y
        direction = math.degrees(math.atan2(-float(normal[1]), -float(normal[0])))
    reach = (landmarks[MIDDLE_TIP, :2] - landmarks[WRIST, :2]) * (width, height)
    length = float(np.hypot(reach[0], reach[1])) / height
    center = (float(landmarks[:, 0].mean()), float(landmarks[:, 1].mean()))
    return Observation(length=length, center=center, tilt=tilt, direction=direction, t=t,
                       normal=(float(normal[0]), float(normal[1]), float(normal[2])), right=right, palm=palm)


class HandTracker:
    """MediaPipe Hands for video: ``track(rgb)`` returns an Observation, or None when no hand is found."""

    VOTES = 9  # the handedness label of the last pictures is voted on: one wrong guess does not flip the hand

    def __init__(self, smoothing: float = 0.5, complexity: int = 1) -> None:
        import mediapipe as mp
        self._hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1, model_complexity=complexity,
                                               min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self._smoothing = smoothing
        self._normal: np.ndarray | None = None
        self._votes: list[float] = []   # + for a right hand, - for a left hand, by the label's confidence

    def _is_right(self, result) -> bool:
        """Right or left hand by the handedness label. MediaPipe assumes a mirrored (selfie) picture, ours are not,
        so its "Left" is the user's right hand."""
        try:
            label = result.multi_handedness[0].classification[0]
            vote = float(label.score) * (1.0 if label.label == "Left" else -1.0)
        except (AttributeError, IndexError, TypeError):
            return True  # no label: the shape decides, as before
        self._votes = [*self._votes, vote][-self.VOTES:]
        return sum(self._votes) >= 0

    def track(self, rgb: np.ndarray, t: float | None = None) -> Observation | None:
        height, width = rgb.shape[:2]
        result = self._hands.process(rgb)
        if not result.multi_hand_landmarks:
            self._normal = None
            self._votes = []
            return None
        landmarks = np.array([[p.x, p.y, p.z] for p in result.multi_hand_landmarks[0].landmark])
        right = self._is_right(result)
        normal = palm_normal(landmarks, width, height)
        if self._normal is not None:  # a light smoothing: the live picture jitters by a few degrees
            normal = self._smoothing * self._normal + (1 - self._smoothing) * normal
            normal = normal / max(float(np.linalg.norm(normal)), 1e-9)
        self._normal = normal
        observation = observation_from_landmarks(landmarks, width, height,
                                                 time.monotonic() if t is None else t, normal=normal, right=right)
        return observation

    def close(self) -> None:
        self._hands.close()


def image_to_rgb(image: QImage) -> np.ndarray:
    """A QImage as an (h, w, 3) uint8 RGB array (a copy: the image may be reused by Qt)."""
    image = image.convertToFormat(QImage.Format.Format_RGB888)
    width, height, stride = image.width(), image.height(), image.bytesPerLine()
    buffer = np.frombuffer(image.constBits(), dtype=np.uint8, count=stride * height)
    return buffer.reshape(height, stride)[:, : width * 3].reshape(height, width, 3).copy()


class HandWorker(QThread):
    """Looks at the newest picture only (older ones are dropped): the guide must follow the live view, not lag it."""

    observed = Signal(object)      # Observation or None
    failed = Signal(str)

    def __init__(self, tracker_factory=HandTracker) -> None:
        super().__init__()
        self._factory = tracker_factory
        self._latest: tuple[np.ndarray, float] | None = None
        import threading
        self._lock = threading.Lock()
        self._wake = threading.Event()

    def submit(self, image: QImage) -> None:
        """Hand over a picture (called from the GUI thread); the previous one, if unprocessed, is replaced."""
        frame = (image_to_rgb(image), time.monotonic())
        with self._lock:
            self._latest = frame
        self._wake.set()

    def stop(self) -> None:
        self.requestInterruption()
        self._wake.set()
        self.wait(3000)

    def run(self) -> None:
        try:
            tracker = self._factory()
        except Exception as exc:  # noqa: BLE001
            reason = " ".join(str(exc).split())[:120]  # one short line: what is wrong is shown, not hidden
            self.failed.emit(f"The hand tracking could not be started ({type(exc).__name__}{': ' + reason if reason else ''}).")
            return
        try:
            while not self.isInterruptionRequested():
                self._wake.wait(0.5)
                self._wake.clear()
                with self._lock:
                    item, self._latest = self._latest, None
                if item is None:
                    continue
                try:
                    self.observed.emit(tracker.track(item[0], item[1]))
                except Exception:  # noqa: BLE001 - one bad picture does not end the guide
                    self.observed.emit(None)
        finally:
            close = getattr(tracker, "close", None)
            if close:
                close()
