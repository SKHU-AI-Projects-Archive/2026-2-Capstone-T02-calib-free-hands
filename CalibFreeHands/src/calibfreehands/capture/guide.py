"""Shooting guide of the hand calibration video: the "plate spinning" motion, in steps the program can check.

The motion is the one of ``data/TalkFile_handcalib_guide.html`` ("접시 돌리기"): the right hand, palm to the camera,
fingers up, is tilted by about 30 degrees and the *side that comes towards the camera* goes round: top -> right ->
bottom -> left.  The guide is not played as a film: it is divided into

  * a hold  - the hand fills the frame like the first picture of the animation and keeps still for 3 s
              (``HOLD_SECONDS``); the recording starts by itself when that is done, and
  * four steps - one per tilt direction.  The animation tilts the guide hand to the direction of the step and waits;
              when the hand in the live picture tilts the same way (``DirectionStep.accepts``) for a short time the
              step is done and the next direction is shown.  After the fourth the hand has to come back to frontal
              (the guide hand glides back); when it has stayed there a moment the recording is stopped.

This module has no Qt and no camera: it holds the geometry of the guide hand (``guide_polygons``), what a hand
observation has to look like (``Observation``, ``matches_start``, ``DirectionStep``) and the state machine that
turns observations into guide states (``GuideSession``).  ``handtrack.py`` produces the observations (MediaPipe),
``guide_view.py`` draws the states.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

DEG = math.pi / 180.0

# ---- what the guide asks for -----------------------------------------------------------------------------------
HOLD_SECONDS = 3.0           # frontal, still, hand of the guide's size: then the recording starts
TILT_DEGREES = 30.0          # the tilt of the plate
GUIDE_TILT_DEGREES = 40.0    # what the guide hand shows: a little more than asked, so that the direction is plain to see
STEP_DIRECTIONS = ("top", "right", "bottom", "left")  # the side that comes towards the camera, in this order
STEP_ANGLES = {"top": -90.0, "right": 0.0, "bottom": 90.0, "left": 180.0}  # image angle (x right, y down)
STEP_MESSAGE = "Tilt the hand like the guide hand"  # the same for every step: the guide hand shows the direction
# the line under it while the tilt is not right yet: which part of the hand comes towards the camera (English source text)
STEP_HINTS = {"top": "Fingertips towards the camera", "right": "Right edge of the hand towards the camera",
              "bottom": "Wrist towards the camera", "left": "Left edge of the hand towards the camera"}

# ---- how exactly the live hand has to match --------------------------------------------------------------------
GUIDE_LENGTH = 0.55          # first frame of the guide: wrist to middle fingertip as a part of the picture height
LENGTH_TOLERANCE = 0.20      # +- (relative) of that length: 0.44 .. 0.66, so never below a third of the short side
CENTER_TOLERANCE = 0.16      # +- of the picture size, around the guide's centre
FRONT_TILT_MAX = 22.0        # degrees: "frontal" means the palm normal is within this of the camera axis
STILL_SPEED_MAX = 0.10       # picture heights per second (over STILL_WINDOW): slower than this is "still"
STILL_WINDOW = 0.6           # seconds over which the speed is measured: frame to frame it is only jitter
HOLD_GRACE = 0.4             # seconds a single bad picture may interrupt the hold without restarting the 5 s
STEP_TILT_MIN = 14.0         # degrees of tilt (from the hand's own still pose) that count as "tilted" (the guide shows 30)
STEP_DIRECTION_TOLERANCE = 45.0  # degrees between the hand's tilt direction and the step's
STEP_HOLD_SECONDS = 0.6      # the right tilt has to be kept this long before the step counts as done
STEP_MIN_SECONDS = 4.0       # a step lasts at least this long
REST_SECONDS = 2.0           # the recording starts with the hand still for this long, then the first step begins
#                              (so a clip is at least REST + 4 x STEP_MIN = 18 s)
LOST_SECONDS = 1.5           # no hand for this long: the guide says so
FRONT_RETURN_TILT_MAX = 10.0  # degrees from the hand's own still pose that count as "back to frontal" at the end
FRONT_HOLD_SECONDS = 1.0     # the hand has to stay frontal this long after the fourth direction, then the recording stops
FRONT_MIN_SECONDS = 2.0      # the final step lasts at least this long (the guide hand is seen coming back)
FRONT_MESSAGE = "Bring the hand back to face the camera"  # the last step: no tilt, like the start
FRONT_HINT = "Palm straight to the camera, hold still"


@dataclass(frozen=True)
class Observation:
    """What the camera picture shows of the hand (all from one frame).

    ``length``  wrist to middle fingertip, as a part of the picture height;
    ``center``  (x, y) of the hand in 0..1 of the picture width/height;
    ``tilt``    degrees between the palm's normal and the camera axis (0 = palm straight to the camera);
    ``direction`` image angle in degrees (0 = right, 90 = down, -90 = up, 180 = left) of the side that is tilted
                towards the camera, None when the hand is (nearly) frontal;
    ``normal``  the palm's unit normal (x right, y down, z away from the camera). A hand is never exactly flat, so
                the steps are judged against the normal of the user's own still hand (``GuideSession.reference``),
                not against the camera axis;
    ``right``   it is a right hand (False: a left hand);
    ``palm``    the palm is what the camera sees (False: the back of the hand).
    """

    length: float
    center: tuple[float, float]
    tilt: float
    direction: float | None
    t: float = 0.0
    normal: tuple[float, float, float] | None = None
    right: bool = True
    palm: bool = True


def relative_tilt(normal: tuple[float, float, float] | None, reference: tuple[float, float, float] | None
                  ) -> tuple[float, float | None]:
    """(degrees, direction) of the palm normal's lean away from the reference normal (the hand's still pose).
    The direction is the image angle of the side that moved towards the camera (0 right, 90 down, -90 up)."""
    if normal is None or reference is None:
        return 0.0, None
    lean_x, lean_y = normal[0] - reference[0], normal[1] - reference[1]
    size = math.hypot(lean_x, lean_y)
    if size < 1e-6:
        return 0.0, None
    return math.degrees(math.asin(min(1.0, size))), math.degrees(math.atan2(-lean_y, -lean_x))

ENTRY_SECONDS = 1.0          # the guide hand glides to a step's tilt in this time, then it stays there (no swinging:
#                              a hand that keeps moving looks like an animation the person has to follow)


def _smooth(k: float) -> float:
    k = min(1.0, max(0.0, k))
    return k * k * (3 - 2 * k)


def angle_difference(a: float, b: float) -> float:
    """Smallest absolute difference between two angles in degrees (0..180)."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def start_pose() -> tuple[float, float]:
    """(length, centre y) of the guide's first frame - the hand the user has to match."""
    return GUIDE_LENGTH, GUIDE_CENTER[1]


def matches_start(observation: Observation | None) -> bool:
    """Is the hand about as large as the guide's first frame, in its place, facing the camera?"""
    if observation is None or not (observation.right and observation.palm):
        return False
    if abs(observation.length - GUIDE_LENGTH) > GUIDE_LENGTH * LENGTH_TOLERANCE:
        return False
    if (abs(observation.center[0] - GUIDE_CENTER[0]) > CENTER_TOLERANCE
            or abs(observation.center[1] - GUIDE_CENTER[1]) > CENTER_TOLERANCE):
        return False
    return observation.tilt <= FRONT_TILT_MAX


def start_problem(observation: Observation | None) -> str:
    """What is wrong with the hand for the first frame (English source text for the guide), '' when nothing."""
    if observation is None:
        return "Show your right hand, palm to the camera"
    if not observation.right:
        return "That is your left hand: use the right hand"
    if not observation.palm:
        return "That is the back of the hand: show the palm"
    if observation.length < GUIDE_LENGTH * (1 - LENGTH_TOLERANCE):
        return "Move the hand closer to the camera"
    if observation.length > GUIDE_LENGTH * (1 + LENGTH_TOLERANCE):
        return "Move the hand further from the camera"
    if (abs(observation.center[0] - GUIDE_CENTER[0]) > CENTER_TOLERANCE
            or abs(observation.center[1] - GUIDE_CENTER[1]) > CENTER_TOLERANCE):
        return "Move the hand to the middle of the picture"
    if observation.tilt > FRONT_TILT_MAX:
        return "Turn the palm straight to the camera"
    return ""


@dataclass(frozen=True)
class DirectionStep:
    direction: str

    @property
    def angle(self) -> float:
        return STEP_ANGLES[self.direction]

    def accepts(self, tilt: float, direction: float | None) -> bool:
        """Does the hand lean (``relative_tilt``) enough towards this step's side?"""
        if direction is None or tilt < STEP_TILT_MIN:
            return False
        return angle_difference(direction, self.angle) <= STEP_DIRECTION_TOLERANCE


# ---- the guide hand --------------------------------------------------------------------------------------------
# 21 joints of a flat right hand, palm to the camera (x right, y down), from the HTML guide.
JOINTS = [(0.026, 1.0), (0.219, 0.788), (0.456, 0.552), (0.532, 0.316), (0.544, 0.065), (0.186, 0.16), (0.133, -0.147),
          (0.103, -0.365), (0.045, -0.561), (-0.017, 0.147), (-0.041, -0.19), (-0.069, -0.448), (-0.097, -0.644),
          (-0.164, 0.193), (-0.179, -0.107), (-0.201, -0.319), (-0.204, -0.524), (-0.333, 0.304), (-0.32, 0.08),
          (-0.32, -0.07), (-0.299, -0.23)]
FINGERS = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
HAND_UNIT = GUIDE_LENGTH / 1.644  # picture heights per model unit: the model is 1.644 long (wrist to middle tip)
PERSPECTIVE = 3.2
HAND_CENTER_Y = 0.54         # the guide hand sits a little low: the instruction band is above it
# where the mean of the 21 landmarks of the guide's first frame is (what ``Observation.center`` measures)
GUIDE_CENTER = (0.5, HAND_CENTER_Y - 0.18 * HAND_UNIT)

# The body of the hand around the joints, in the same model units, so that the guide reads as a human hand (a real
# hand: tapered fingers with round tips, a thumb that grows out of the thenar pad, a palm with a heel and a wrist)
# and not as a polygon. Half widths of the five fingers at their four joints (base .. tip):
FINGER_HALF_WIDTHS = [(0.125, 0.112, 0.094, 0.076), (0.080, 0.076, 0.070, 0.062), (0.082, 0.078, 0.072, 0.064),
                      (0.077, 0.073, 0.068, 0.060), (0.070, 0.065, 0.060, 0.052)]
FINGER_BASE_EXTENSION = 0.16  # a finger starts this far inside the palm so that it grows out of it
# Closed outline of the palm with the wrist (smoothed by a Catmull-Rom spline), clockwise on the screen.
PALM_OUTLINE = [(-0.17, 1.24), (-0.20, 1.10), (-0.31, 0.84), (-0.395, 0.52), (-0.385, 0.27), (-0.30, 0.17),
                (-0.164, 0.12), (-0.017, 0.07), (0.115, 0.08), (0.230, 0.14), (0.305, 0.27), (0.330, 0.47),
                (0.345, 0.74), (0.320, 0.97), (0.250, 1.10), (0.215, 1.24)]


def _spline(points: list[tuple[float, float]], samples: int = 8) -> list[tuple[float, float]]:
    """A closed Catmull-Rom curve through ``points`` (smooth corners without a drawing library)."""
    n, out = len(points), []
    for i in range(n):
        p0, p1, p2, p3 = points[i - 1], points[i], points[(i + 1) % n], points[(i + 2) % n]
        for s in range(samples):
            t = s / samples
            t2, t3 = t * t, t * t * t
            out.append(tuple(0.5 * (2 * p1[k] + (-p0[k] + p2[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2
                                    + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3) for k in (0, 1)))
    return out


def _finger_outline(chain: tuple, half_widths: tuple, cap_samples: int = 10) -> list[tuple[float, float]]:
    """The closed outline of one finger: a tapered band along its joints with a round tip."""
    centre = [JOINTS[i] for i in chain]
    # start inside the palm: extend backwards along the first segment
    dx, dy = centre[0][0] - centre[1][0], centre[0][1] - centre[1][1]
    size = math.hypot(dx, dy) or 1.0
    start = (centre[0][0] + dx / size * FINGER_BASE_EXTENSION, centre[0][1] + dy / size * FINGER_BASE_EXTENSION)
    widths = [half_widths[0] * 1.02, *half_widths]
    line = [start, *centre]
    # the tip landmark is the end of the finger: the round cap ends there
    tip_dx, tip_dy = line[-1][0] - line[-2][0], line[-1][1] - line[-2][1]
    tip_size = math.hypot(tip_dx, tip_dy) or 1.0
    ux, uy = tip_dx / tip_size, tip_dy / tip_size
    radius = widths[-1]
    line[-1] = (line[-1][0] - ux * radius, line[-1][1] - uy * radius)
    left, right = [], []
    for i, (x, y) in enumerate(line):
        a, b = line[max(i - 1, 0)], line[min(i + 1, len(line) - 1)]
        tx, ty = b[0] - a[0], b[1] - a[1]
        norm = math.hypot(tx, ty) or 1.0
        nx, ny = -ty / norm, tx / norm
        left.append((x + nx * widths[i], y + ny * widths[i]))
        right.append((x - nx * widths[i], y - ny * widths[i]))
    end_x, end_y = line[-1]
    base_angle = math.atan2(uy, ux)
    cap = [(end_x + radius * math.cos(base_angle + math.pi / 2 - math.pi * k / cap_samples),
            end_y + radius * math.sin(base_angle + math.pi / 2 - math.pi * k / cap_samples))
           for k in range(1, cap_samples)]
    return left + cap + right[::-1]


def hand_shapes() -> list[list[tuple[float, float]]]:
    """The parts of the hand in model units: the palm with the wrist first, then the five fingers (thumb first)."""
    shapes = [_spline(PALM_OUTLINE)]
    shapes += [_finger_outline(chain, widths) for chain, widths in zip(FINGERS, FINGER_HALF_WIDTHS)]
    return shapes


def _project(points, rx_deg: float, ry_deg: float, scale: float, shift: tuple[float, float], aspect: float):
    """Model points (x right, y down) tilted by ``rx`` (fingertips towards the camera) and ``ry`` (right side towards
    the camera) and seen in perspective: (x, y) in 0..1 of the picture of the given aspect (width / height)."""
    rx, ry = rx_deg * DEG, ry_deg * DEG
    cx, sx, cy, sy = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry)
    unit = HAND_UNIT * scale
    out = []
    for x, y in points:
        y -= 0.18
        y1, z1 = y * cx, y * sx
        x2, z2 = x * cy + z1 * sy, -x * sy + z1 * cy
        depth = PERSPECTIVE / (PERSPECTIVE + z2)
        out.append((0.5 + shift[0] + unit * x2 * depth / aspect, HAND_CENTER_Y + shift[1] + unit * y1 * depth))
    return out


def guide_points(rx_deg: float, ry_deg: float, scale: float = 1.0, shift: tuple[float, float] = (0.0, 0.0),
                 aspect: float = 16 / 9) -> list[tuple[float, float]]:
    """The 21 joints of the guide hand, tilted by ``rx`` (fingertips towards the camera) and ``ry`` (right side
    towards the camera), as (x, y) in 0..1 of the picture (y down). No camera needed: pure geometry."""
    return _project(JOINTS, rx_deg, ry_deg, scale, shift, aspect)


def guide_shapes(rx_deg: float, ry_deg: float, scale: float = 1.0, aspect: float = 16 / 9) -> list[list[tuple[float, float]]]:
    """The outlines to draw (palm with wrist, then the five fingers) as lists of (x, y) in 0..1 of the picture.
    There are no joint dots and no skeleton: the guide is a hand shape, not keypoints."""
    return [_project(shape, rx_deg, ry_deg, scale, (0.0, 0.0), aspect) for shape in hand_shapes()]


def finger_clips(rx_deg: float, ry_deg: float, scale: float = 1.0, aspect: float = 16 / 9
                 ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Where the edge of a finger is drawn inside the hand: (the thumb's region, the four fingers' region) as picture
    polygons. The part of a finger that lies in the palm has no edge, so that it does not show as a box."""
    thumb = [(0.0, -1.2), (0.9, -1.2), (0.9, 0.50), (0.0, 0.50)]
    fingers = [(-0.7, -1.2), (0.5, -1.2), (0.5, 0.13), (-0.7, 0.13)]
    return (_project(thumb, rx_deg, ry_deg, scale, (0.0, 0.0), aspect),
            _project(fingers, rx_deg, ry_deg, scale, (0.0, 0.0), aspect))


def pose_lean(pose: tuple[float, float]) -> tuple[float, float] | None:
    """(image angle in degrees, tilt in degrees) of the side of the guide hand that is nearer to the camera in this
    pose (0 right, 90 down, -90 up, 180 left), None when it is frontal."""
    rx, ry = pose
    tilt = math.hypot(rx, ry)
    if tilt < 0.5:
        return None
    return math.degrees(math.atan2(-rx, ry)), tilt


def tilt_pose(angle_deg: float, tilt_deg: float) -> tuple[float, float]:
    """(rx, ry) of the hand tilted by ``tilt`` towards image angle ``angle`` (0 right, 90 down, -90 up, 180 left),
    in the HTML's convention: rx tilts the fingertips towards the camera, ry the right side."""
    a = angle_deg * DEG
    return -tilt_deg * math.sin(a), tilt_deg * math.cos(a)


# ---- the session -----------------------------------------------------------------------------------------------
PHASE_WAIT, PHASE_HOLD, PHASE_STEPS, PHASE_FRONT, PHASE_DONE = "wait", "hold", "steps", "front", "done"


@dataclass
class GuideState:
    """Everything the screen shows for the guide at one moment."""

    phase: str = PHASE_WAIT
    message: str = "Show your right hand, palm to the camera"   # the big line (English source text)
    detail: str = ""                                            # the smaller line under it
    countdown: float | None = None                              # seconds left of the hold before the recording
    rest_left: float | None = None                              # seconds left of the still start of the recording
    step: int = 0                                               # 0-based index of the current step
    steps_total: int = len(STEP_DIRECTIONS)
    step_progress: float = 0.0                                  # 0..1 of the correct tilt kept in this step
    pose: tuple[float, float] = (0.0, 0.0)                      # (rx, ry) of the guide hand now
    good: bool = False                                          # the live hand matches what is asked now
    recording: bool = False
    finished: bool = False
    hand_lost: bool = False
    # events for the page, each True for one update only
    start_recording: bool = False
    stop_recording: bool = False


@dataclass
class GuideSession:
    """The guide's state machine. ``update(observation, now)`` is called for every picture (observation None when
    no right hand was seen); ``now`` is a clock in seconds. It returns the :class:`GuideState` to show."""

    hold_seconds: float = HOLD_SECONDS
    step_hold_seconds: float = STEP_HOLD_SECONDS
    step_min_seconds: float = STEP_MIN_SECONDS
    rest_seconds: float = REST_SECONDS
    phase: str = PHASE_WAIT
    step: int = 0
    _still_since: float | None = field(default=None, repr=False)
    _recent: list = field(default_factory=list, repr=False)     # (t, centre) of the last STILL_WINDOW seconds
    _last_still: float = field(default=0.0, repr=False)
    _step_started: float = field(default=0.0, repr=False)
    _front_started: float = field(default=0.0, repr=False)
    _rest_until: float | None = field(default=None, repr=False)   # the still part at the start of the recording
    _good_since: float | None = field(default=None, repr=False)
    _last_seen: float = field(default=0.0, repr=False)
    _pose_from: tuple[float, float] = field(default=(0.0, 0.0), repr=False)
    _pose_since: float = field(default=0.0, repr=False)
    reference: tuple[float, float, float] | None = field(default=None, repr=False)
    _normals: list = field(default_factory=list, repr=False)

    def reset(self) -> None:
        self.phase, self.step = PHASE_WAIT, 0
        self._still_since = self._good_since = None
        self._recent = []
        self._pose_from = (0.0, 0.0)
        self._rest_until = None
        self.reference, self._normals = None, []

    # -- helpers ------------------------------------------------------------------------------------------------
    def _is_still(self, obs: Observation) -> bool:
        """Has the hand's centre moved less than STILL_SPEED_MAX over the last STILL_WINDOW seconds?"""
        self._recent.append((obs.t, obs.center))
        while self._recent and obs.t - self._recent[0][0] > STILL_WINDOW:
            self._recent.pop(0)
        first_t, first = self._recent[0]
        if obs.t - first_t < STILL_WINDOW / 2:  # not enough history to say it moves
            return True
        # the way the centre went (not only start to end: a hand swinging back and forth ends where it began)
        way = sum(math.hypot(b[1][0] - a[1][0], b[1][1] - a[1][1]) for a, b in zip(self._recent, self._recent[1:]))
        return way / (obs.t - first_t) <= STILL_SPEED_MAX

    def step_pose(self, index: int, now: float) -> tuple[float, float]:
        """The guide hand while step ``index`` runs: it glides from the previous pose to this step's tilt in 1 s and
        then stays there, still, until the step is done. The pose to take is what is asked, not a movement to copy."""
        target = tilt_pose(STEP_ANGLES[STEP_DIRECTIONS[index]], GUIDE_TILT_DEGREES)
        elapsed = max(0.0, now - self._pose_since)
        if elapsed >= ENTRY_SECONDS:
            return target
        k = _smooth(elapsed / ENTRY_SECONDS)
        return (self._pose_from[0] + (target[0] - self._pose_from[0]) * k,
                self._pose_from[1] + (target[1] - self._pose_from[1]) * k)

    def begin_steps(self, now: float, normal: tuple[float, float, float] | None) -> None:
        """The recording was started by hand (the button) before the 5 s were over: go on with the steps, taking the
        hand's current palm normal as its still pose."""
        self.phase, self.step = PHASE_STEPS, 0
        self.reference = normal
        self._rest_until = now + self.rest_seconds
        self._pose_from, self._pose_since = (0.0, 0.0), now
        self._good_since = None

    def _mean_normal(self) -> tuple[float, float, float] | None:
        """The hand's own still pose: the mean palm normal of the hold (the later half, when it is really still)."""
        normals = self._normals[len(self._normals) // 2:] or self._normals
        if not normals:
            return None
        total = [sum(n[i] for n in normals) / len(normals) for i in range(3)]
        size = math.sqrt(sum(v * v for v in total)) or 1.0
        return (total[0] / size, total[1] / size, total[2] / size)

    # -- the update ---------------------------------------------------------------------------------------------
    def update(self, observation: Observation | None, now: float) -> GuideState:
        if observation is not None:
            self._last_seen = now
        lost = observation is None and now - self._last_seen > LOST_SECONDS and self._last_seen > 0
        state = GuideState(phase=self.phase, hand_lost=lost)

        if self.phase == PHASE_WAIT or self.phase == PHASE_HOLD:
            problem = start_problem(observation)
            fits = matches_start(observation)
            still = fits and observation is not None and self._is_still(observation)
            if still:
                self._last_still = now
            elif (self._still_since is not None and now - self._last_still <= HOLD_GRACE):
                still = True  # a single bad picture (the tracker lost the hand for a frame) does not restart the hold
            if still:
                if self._still_since is None:
                    self._still_since = now
                    self._normals = []
                if observation is not None and observation.normal is not None:
                    self._normals.append(observation.normal)
                remaining = self.hold_seconds - (now - self._still_since)
                if remaining <= 0:
                    self.reference = self._mean_normal()
                    self.phase = PHASE_STEPS
                    self.step = 0
                    self._rest_until = now + self.rest_seconds
                    self._pose_from, self._pose_since = (0.0, 0.0), now
                    self._good_since = None
                    state = GuideState(phase=PHASE_STEPS, start_recording=True, recording=True)
                    return self._steps_state(state, observation, now, first=True)
                self.phase = PHASE_HOLD
                state.phase = PHASE_HOLD
                state.countdown = remaining
                state.good = True
                state.message = "Hold still"
                state.detail = "The recording starts by itself"
            else:
                self._still_since = None
                self.phase = PHASE_WAIT
                state.phase = PHASE_WAIT
                if fits:  # right place and size, but moving
                    state.message = "Hold the hand still"
                    state.detail = f"Keep it as it is for {int(self.hold_seconds)} seconds"
                else:
                    state.message = problem or "Hold the hand still"
                    state.detail = "Place the hand like the guide hand, the whole hand in the picture"
            state.pose = (0.0, 0.0)
            return state

        if self.phase == PHASE_STEPS:
            state.recording = True
            return self._steps_state(state, observation, now)

        if self.phase == PHASE_FRONT:
            state.recording = True
            return self._front_state(state, observation, now)

        state.phase = PHASE_DONE
        state.finished = state.recording = False
        state.message = "Done"
        state.detail = "The recording is finished"
        state.step, state.step_progress = len(STEP_DIRECTIONS), 1.0
        return state

    def _steps_state(self, state: GuideState, observation: Observation | None, now: float, first: bool = False
                     ) -> GuideState:
        index = self.step
        step = DirectionStep(STEP_DIRECTIONS[index])
        state.phase = PHASE_STEPS
        state.recording = True
        state.step = index
        if self._rest_until is not None:
            if now < self._rest_until:  # the hand is still at the start of the recording: the guide hand is too
                state.rest_left = self._rest_until - now
                state.good = True
                state.pose = (0.0, 0.0)
                state.message = "Hold still"
                state.detail = "The movement starts in a moment"
                if state.hand_lost:
                    state.message, state.detail = "Show your right hand again", "The hand has to stay in the picture"
                return state
            self._rest_until = None  # over: the first step starts now, from the frontal pose
            self._step_started = now
            self._pose_from, self._pose_since = (0.0, 0.0), now
            self._good_since = None
        tilt, direction = relative_tilt(observation.normal if observation else None, self.reference)
        good = step.accepts(tilt, direction)
        if good:
            if self._good_since is None:
                self._good_since = now
            kept = now - self._good_since
        else:
            self._good_since = None
            kept = 0.0
        progress = min(1.0, kept / self.step_hold_seconds)
        state.good, state.step_progress = good, progress
        state.pose = self.step_pose(index, now)
        state.message = STEP_MESSAGE
        state.detail = STEP_HINTS[STEP_DIRECTIONS[index]] if not good else "Good, keep it there"
        if state.hand_lost:
            state.message = "Show your right hand again"
            state.detail = "The hand has to stay in the picture"
        if good and kept >= self.step_hold_seconds and now - self._step_started >= self.step_min_seconds:
            current = state.pose
            if index + 1 < len(STEP_DIRECTIONS):
                self.step = index + 1
                self._step_started = now
                self._pose_from, self._pose_since = current, now
                self._good_since = None
                state.step_progress = 1.0
            else:  # the fourth direction is done: the hand has to come back to frontal before the recording stops
                self.phase = PHASE_FRONT
                self._front_started = now
                self._pose_from, self._pose_since = current, now
                self._good_since = None
                state.phase = PHASE_FRONT
                state.step, state.step_progress = len(STEP_DIRECTIONS), 1.0
                state.message, state.detail = FRONT_MESSAGE, FRONT_HINT
        return state

    def _front_state(self, state: GuideState, observation: Observation | None, now: float) -> GuideState:
        """The last step: the guide hand glides back to frontal, like at the start. The recording stops when the live
        hand is back in its still pose (``FRONT_RETURN_TILT_MAX``) for ``FRONT_HOLD_SECONDS``."""
        state.phase = PHASE_FRONT
        state.recording = True
        state.step, state.steps_total = len(STEP_DIRECTIONS), len(STEP_DIRECTIONS)
        k = _smooth((now - self._pose_since) / ENTRY_SECONDS)
        state.pose = (self._pose_from[0] * (1 - k), self._pose_from[1] * (1 - k))
        tilt, _ = relative_tilt(observation.normal if observation else None, self.reference)
        good = observation is not None and tilt <= FRONT_RETURN_TILT_MAX
        if good:
            if self._good_since is None:
                self._good_since = now
            kept = now - self._good_since
        else:
            self._good_since = None
            kept = 0.0
        state.good, state.step_progress = good, 1.0
        state.message = FRONT_MESSAGE
        state.detail = "Good, keep it there" if good else FRONT_HINT
        if state.hand_lost:
            state.message, state.detail = "Show your right hand again", "The hand has to stay in the picture"
        if good and kept >= FRONT_HOLD_SECONDS and now - self._front_started >= FRONT_MIN_SECONDS:
            self.phase = PHASE_DONE
            state.phase = PHASE_DONE
            state.finished = state.stop_recording = True
            state.recording = False
            state.step_progress = 1.0
            state.message = "Done"
            state.detail = "The recording is finished"
        return state
