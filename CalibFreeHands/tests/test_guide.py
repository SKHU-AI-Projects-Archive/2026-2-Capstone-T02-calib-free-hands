"""The shooting guide: guide hand geometry, what a hand observation has to look like, the state machine, and
(when MediaPipe and the recorded hand videos are there) the tracker on a real plate-spinning video."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from calibfreehands.capture import guide as g
from calibfreehands.capture.handtrack import observation_from_landmarks, palm_normal

REFERENCE = (0.06, 0.22, -0.97)  # the palm normal of a real, still hand (a hand is never exactly flat)


def normal_for(tilt: float, direction: float, reference=REFERENCE) -> tuple[float, float, float]:
    """The palm normal of a hand tilted by ``tilt`` degrees towards image angle ``direction`` from the reference."""
    lean = math.sin(math.radians(tilt))
    a = math.radians(direction)
    x, y = reference[0] - lean * math.cos(a), reference[1] - lean * math.sin(a)
    return (x, y, -math.sqrt(max(0.0, 1 - x * x - y * y)))


def obs(t, tilt=0.0, direction=None, length=g.GUIDE_LENGTH, center=(0.5, 0.5), normal=None):
    if normal is None:
        normal = normal_for(tilt, direction if direction is not None else 0.0) if tilt else REFERENCE
    return g.Observation(length=length, center=center, tilt=13.0, direction=None, t=t, normal=normal)


# ---- geometry --------------------------------------------------------------------------------------------------
def test_guide_hand_first_frame_has_the_size_the_hand_has_to_match():
    pts = g.guide_points(0, 0)
    length = math.hypot((pts[12][0] - pts[0][0]) * 16 / 9, pts[12][1] - pts[0][1])
    assert length == pytest.approx(g.GUIDE_LENGTH, rel=0.02)
    assert all(0 < x < 1 and 0 < y < 1 for x, y in pts)  # the whole hand is in the picture


def test_guide_hand_is_a_silhouette_without_keypoints():
    shapes = g.guide_shapes(0, 0)
    assert len(shapes) == 6                                   # the palm with the wrist and the five fingers
    assert all(len(shape) > 15 for shape in shapes)          # smooth outlines, not a few corner points
    assert all(0 < x < 1 and 0 < y < 1 for shape in shapes for x, y in shape)
    palm = shapes[0]
    # the wrist is narrower than the palm and the palm is wider than a finger: it is a hand, not a block
    width = lambda points, y0, y1: (max(x for x, y in points if y0 <= y <= y1) - min(x for x, y in points if y0 <= y <= y1))
    ys = [y for _, y in palm]
    top, bottom = min(ys), max(ys)
    assert width(palm, top + 0.45 * (bottom - top), top + 0.5 * (bottom - top)) > width(palm, bottom - 0.05, bottom)


def test_the_guide_hand_keeps_its_size_in_other_picture_shapes():
    wide, square = g.guide_points(0, 0, aspect=16 / 9), g.guide_points(0, 0, aspect=1.0)
    assert (wide[4][0] - 0.5) * 16 / 9 == pytest.approx(square[4][0] - 0.5, rel=1e-6)


def test_pose_lean_points_to_the_nearer_side():
    assert g.pose_lean((0, 0)) is None
    for name in g.STEP_DIRECTIONS:
        angle, tilt = g.pose_lean(g.tilt_pose(g.STEP_ANGLES[name], 30))
        assert tilt == pytest.approx(30) and g.angle_difference(angle, g.STEP_ANGLES[name]) < 1e-6


def test_tilt_pose_follows_the_html_convention():
    assert g.tilt_pose(g.STEP_ANGLES["top"], 30) == pytest.approx((30, 0), abs=1e-9)    # fingertips to the camera
    assert g.tilt_pose(g.STEP_ANGLES["right"], 30) == pytest.approx((0, 30), abs=1e-9)  # right side to the camera
    assert g.tilt_pose(g.STEP_ANGLES["bottom"], 30) == pytest.approx((-30, 0), abs=1e-9)
    assert g.tilt_pose(g.STEP_ANGLES["left"], 30) == pytest.approx((0, -30), abs=1e-9)


def test_the_order_is_the_html_order():
    assert g.STEP_DIRECTIONS == ("top", "right", "bottom", "left")


@pytest.mark.parametrize("direction", g.STEP_DIRECTIONS)
def test_a_hand_tilted_like_the_guide_is_recognised_in_that_direction(direction):
    """Rotate the guide's own 3D hand like the HTML does and read the palm normal back: tilt and direction match."""
    rx, ry = (math.radians(v) for v in g.tilt_pose(g.STEP_ANGLES[direction], 30))
    cx, sx, cy, sy = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry)
    pts = []
    for x, y in g.JOINTS:
        y -= 0.18
        y1, z1 = y * cx, y * sx
        pts.append((x * cy + z1 * sy, y1, -x * sy + z1 * cy))
    landmarks = np.array(pts) / 4 + 0.5  # normalised like MediaPipe; the scaling keeps x, y, z in proportion
    observation = observation_from_landmarks(landmarks, 1, 1)
    assert observation.tilt == pytest.approx(30, abs=1.5)
    assert g.angle_difference(observation.direction, g.STEP_ANGLES[direction]) < 3


def test_palm_normal_of_a_flat_right_palm_points_to_the_camera():
    flat = np.array([(x, y, 0.0) for x, y in g.JOINTS]) / 4 + 0.5
    normal = palm_normal(flat, 1, 1)
    assert normal[2] < -0.99


def test_back_of_the_hand_is_not_a_palm_to_the_camera():
    mirrored = np.array([(-x, y, 0.0) for x, y in g.JOINTS]) / 4 + 0.5  # a left palm / the back of a right hand
    assert palm_normal(mirrored, 1, 1)[2] > 0.99
    assert not g.matches_start(observation_from_landmarks(mirrored, 1, 1))


def test_the_back_of_a_left_hand_is_not_taken_for_a_right_palm():
    """The outline of a left hand's back is the one of a right hand's palm: only the label tells them apart."""
    flat = np.array([(x, y, 0.0) for x, y in g.JOINTS]) / 4 + 0.5
    flat[:, 1] = flat[:, 1] * 0.5 + 0.25   # (keeps the hand in the picture)
    right_palm = observation_from_landmarks(flat, 1, 1, right=True)
    left_back = observation_from_landmarks(flat, 1, 1, right=False)  # same outline, but the label says: left hand
    assert right_palm.right and right_palm.palm and not left_back.right
    assert g.start_problem(left_back).startswith("That is your left hand")
    assert not g.matches_start(left_back)
    mirrored = np.array([(-x, y, 0.0) for x, y in g.JOINTS]) / 4 + 0.5
    right_back = observation_from_landmarks(mirrored, 1, 1, right=True)   # a right hand showing its back
    assert right_back.right and not right_back.palm
    assert g.start_problem(right_back) == "That is the back of the hand: show the palm"
    left_palm = observation_from_landmarks(mirrored, 1, 1, right=False)  # a left hand showing its palm
    assert left_palm.palm and g.start_problem(left_palm).startswith("That is your left hand")


def test_relative_tilt_is_measured_from_the_hands_own_pose():
    tilt, direction = g.relative_tilt(normal_for(30, -90), REFERENCE)
    assert tilt == pytest.approx(30, abs=2) and direction == pytest.approx(-90, abs=2)
    assert g.relative_tilt(REFERENCE, REFERENCE)[1] is None
    assert g.relative_tilt(None, REFERENCE) == (0.0, None)


# ---- start pose ------------------------------------------------------------------------------------------------
def test_start_pose_checks_size_place_and_frontal_palm():
    assert g.matches_start(obs(0))
    assert not g.matches_start(None)
    assert g.start_problem(obs(0, length=0.2)) == "Move the hand closer to the camera"
    assert g.start_problem(obs(0, length=0.7)) == "Move the hand further from the camera"
    assert g.start_problem(obs(0, center=(0.9, 0.5))) == "Move the hand to the middle of the picture"
    sideways = g.Observation(g.GUIDE_LENGTH, (0.5, 0.5), tilt=50.0, direction=0.0, normal=normal_for(50, 0))
    assert g.start_problem(sideways) == "Turn the palm straight to the camera"
    assert g.GUIDE_LENGTH * (1 - g.LENGTH_TOLERANCE) >= 0.4   # the hand is at least ~ a third of the short side
    assert g.start_problem(None) == "Show your right hand, palm to the camera"
    assert g.start_problem(obs(0)) == ""


# ---- the state machine -----------------------------------------------------------------------------------------
def run(session, items):
    """items: (t, observation); returns the list of states."""
    return [session.update(o, t) for t, o in items]


def test_three_seconds_still_start_the_recording_once():
    session = g.GuideSession()
    states = run(session, [(t / 10, obs(t / 10)) for t in range(0, 45)])
    starts = [i for i, s in enumerate(states) if s.start_recording]
    assert len(starts) == 1 and starts[0] >= 30           # not before 3 s of holding
    assert states[10].phase == g.PHASE_HOLD and states[10].countdown == pytest.approx(2.0, abs=0.15)
    assert states[0].countdown == pytest.approx(3.0, abs=0.05)
    assert states[starts[0]].recording and states[starts[0] + 1].phase == g.PHASE_STEPS
    unit = np.array(REFERENCE) / np.linalg.norm(REFERENCE)
    assert session.reference == pytest.approx(tuple(unit), abs=1e-6)  # the hold's mean normal, as a unit vector


def test_the_countdown_restarts_when_the_hand_leaves_or_moves():
    session = g.GuideSession()
    run(session, [(t / 10, obs(t / 10)) for t in range(0, 20)])           # 2 s of hold
    gone = run(session, [(2.0 + t / 10, None) for t in range(0, 10)])      # the hand disappears for 1 s
    assert gone[-1].phase == g.PHASE_WAIT and gone[-1].countdown is None and not gone[-1].start_recording
    assert gone[-1].message == "Show your right hand, palm to the camera"
    again = session.update(obs(4.0), 4.0)
    assert again.countdown == pytest.approx(3.0, abs=0.05)                  # counted from the start again


def test_one_bad_picture_does_not_restart_the_hold():
    session = g.GuideSession()
    run(session, [(t / 10, obs(t / 10)) for t in range(0, 20)])
    session.update(None, 2.0)  # the tracker lost the hand for one picture
    state = session.update(obs(2.1), 2.1)
    assert state.phase == g.PHASE_HOLD and state.countdown == pytest.approx(3 - 2.1, abs=0.15)


def test_a_moving_hand_does_not_count_as_still():
    session = g.GuideSession()
    wave = lambda t: 0.5 + 0.1 * math.sin(math.pi * t / 10)  # swings left and right in the allowed area, ~0.3 /s
    states = run(session, [(t / 10, obs(t / 10, center=(wave(t), 0.5))) for t in range(0, 80)])
    assert not any(s.start_recording for s in states)
    assert states[-1].message == "Hold the hand still"


def test_a_left_hand_is_told_so():
    session = g.GuideSession()
    left = g.Observation(g.GUIDE_LENGTH, (0.5, 0.5), 13.0, None, 0.0, REFERENCE, right=False, palm=False)
    state = session.update(left, 0.0)
    assert state.phase == g.PHASE_WAIT and state.message == "That is your left hand: use the right hand"
    back = g.Observation(g.GUIDE_LENGTH, (0.5, 0.5), 13.0, None, 0.1, REFERENCE, right=True, palm=False)
    assert session.update(back, 0.1).message == "That is the back of the hand: show the palm"


def test_wrong_place_says_what_to_do():
    session = g.GuideSession()
    state = session.update(obs(0, length=0.2), 0)
    assert state.phase == g.PHASE_WAIT and state.message == "Move the hand closer to the camera"


def started(session, now=0.0):
    """A session that has just started the steps (hold done with a hand like REFERENCE)."""
    t = now
    state = None
    while True:
        state = session.update(obs(t), t)
        t += 0.1
        if state.start_recording:
            return t


def test_the_steps_follow_the_four_directions_then_the_hand_comes_back_and_the_recording_stops():
    session = g.GuideSession(hold_seconds=1.0, step_min_seconds=1.0, step_hold_seconds=0.5, rest_seconds=0.0)
    t = started(session)
    seen, stops = [], []
    for index, direction in enumerate(g.STEP_DIRECTIONS):
        end = t + 6
        while t < end:
            state = session.update(obs(t, 30, g.STEP_ANGLES[direction]), t)
            seen.append((state.step, state.phase))
            if state.stop_recording:
                stops.append(index)
            t += 0.1
            if state.step != index or state.phase != g.PHASE_STEPS:
                break
    assert [s for s, p in seen if p == g.PHASE_STEPS][0] == 0
    assert {s for s, _ in seen} >= {0, 1, 2, 3}
    assert stops == []                                       # the fourth direction alone does not stop it
    assert session.phase == g.PHASE_FRONT
    # still tilted (the fourth direction kept): not back yet, however long
    for _ in range(40):
        state = session.update(obs(t, 30, g.STEP_ANGLES["left"]), t)
        t += 0.1
        assert state.phase == g.PHASE_FRONT and not state.stop_recording and not state.good
    # the hand comes back to its still pose: the recording stops after FRONT_HOLD_SECONDS
    stopped_after = None
    for i in range(60):
        state = session.update(obs(t), t)
        t += 0.1
        if state.stop_recording:
            stopped_after = (i + 1) * 0.1
            break
    assert stopped_after is not None and stopped_after >= g.FRONT_HOLD_SECONDS
    assert state.finished and session.update(obs(t), t).phase == g.PHASE_DONE


def test_the_guide_hand_glides_back_to_frontal_in_the_last_step():
    session = g.GuideSession(hold_seconds=1.0, step_min_seconds=1.0, step_hold_seconds=0.5, rest_seconds=0.0)
    t = started(session)
    for direction in g.STEP_DIRECTIONS:
        while session.phase == g.PHASE_STEPS and session.step == g.STEP_DIRECTIONS.index(direction):
            session.update(obs(t, 30, g.STEP_ANGLES[direction]), t)
            t += 0.1
    assert session.phase == g.PHASE_FRONT
    first = session.update(obs(t, 30, g.STEP_ANGLES["left"]), t)
    later = session.update(obs(t + g.ENTRY_SECONDS + 0.1, 30, g.STEP_ANGLES["left"]), t + g.ENTRY_SECONDS + 0.1)
    assert first.message == g.FRONT_MESSAGE and first.pose != (0.0, 0.0)
    assert later.pose == (0.0, 0.0)


def test_the_wrong_direction_does_not_advance_a_step():
    session = g.GuideSession(hold_seconds=1.0, step_min_seconds=0.5, step_hold_seconds=0.5, rest_seconds=0.0)
    t = started(session)
    for _ in range(60):                                       # 6 s of tilting to the LEFT while the guide asks "top"
        state = session.update(obs(t, 30, g.STEP_ANGLES["left"]), t)
        t += 0.1
    assert state.step == 0 and not state.good and state.step_progress == 0.0


def test_a_step_lasts_at_least_its_minimum_time():
    session = g.GuideSession(hold_seconds=1.0, step_min_seconds=5.0, step_hold_seconds=0.5, rest_seconds=0.0)
    t0 = started(session)
    t = t0
    while t < t0 + 3:
        state = session.update(obs(t, 30, g.STEP_ANGLES["top"]), t)
        t += 0.1
    assert state.step == 0 and state.good and state.step_progress == 1.0  # right, but not before the 5 s are over
    while t < t0 + 5.3:
        state = session.update(obs(t, 30, g.STEP_ANGLES["top"]), t)
        t += 0.1
    assert state.step == 1


def test_losing_the_hand_in_a_step_is_said():
    session = g.GuideSession(hold_seconds=1.0, rest_seconds=0.0)
    t = started(session)
    session.update(obs(t), t)
    state = None
    for k in range(25):
        state = session.update(None, t + 0.1 * (k + 1))
    assert state.hand_lost and state.message == "Show your right hand again"


def test_the_guide_hand_glides_to_each_direction_and_then_stays_still():
    session = g.GuideSession(hold_seconds=1.0, step_min_seconds=1.0, step_hold_seconds=0.3, rest_seconds=0.0)
    t = started(session)
    target = g.tilt_pose(g.STEP_ANGLES["top"], g.GUIDE_TILT_DEGREES)
    first = session.update(obs(t), t).pose
    arrived = session.update(obs(t + 1.0), t + 1.0).pose
    assert first == pytest.approx((0, 0), abs=4)                           # starts frontal
    assert arrived == pytest.approx(target, abs=0.01)                      # waits at the tilt
    # once there it does not move any more, however long the step lasts (no swinging back and forth)
    for k in range(0, 200):
        assert session.step_pose(0, t - 0.1 + 1.0 + k * 0.1) == pytest.approx(target, abs=1e-9)
    # on the way it only moves towards the same side: the direction does not change while it glides
    for k in range(0, 20):
        lean = g.pose_lean(session.step_pose(0, t - 0.1 + k * 0.05))
        assert lean is None or g.angle_difference(lean[0], g.STEP_ANGLES["top"]) < 1e-6


def test_the_recording_starts_with_a_still_rest_before_the_first_movement():
    session = g.GuideSession(hold_seconds=1.0, step_min_seconds=1.0, step_hold_seconds=0.3, rest_seconds=2.0)
    t = started(session)
    t_start = t - 0.1
    # the hand tilts at once, but for the first 2 s nothing counts and the guide hand does not move
    for k in range(15):
        state = session.update(obs(t + k * 0.1, 30, g.STEP_ANGLES["top"]), t + k * 0.1)
        assert state.rest_left is not None and state.pose == (0.0, 0.0) and state.step == 0
        assert state.message == "Hold still" and state.step_progress == 0.0 and not state.stop_recording
    assert state.rest_left == pytest.approx(2.0 - (t + 1.4 - t_start), abs=0.15)
    state = session.update(obs(t_start + 2.1, 30, g.STEP_ANGLES["top"]), t_start + 2.1)
    assert state.rest_left is None and state.message == g.STEP_MESSAGE         # now the first step
    later = session.update(obs(t_start + 3.2, 30, g.STEP_ANGLES["top"]), t_start + 3.2)
    assert later.pose == pytest.approx(g.tilt_pose(g.STEP_ANGLES["top"], g.GUIDE_TILT_DEGREES), abs=0.5)


def test_the_button_in_the_hold_also_starts_with_the_rest():
    session = g.GuideSession(rest_seconds=2.0)
    session.begin_steps(10.0, REFERENCE)
    state = session.update(obs(10.5), 10.5)
    assert state.phase == g.PHASE_STEPS and state.rest_left == pytest.approx(1.5, abs=0.01)


def test_the_guide_takes_three_seconds_of_hold_a_still_rest_and_steps_of_four_seconds():
    assert g.HOLD_SECONDS == 3.0 and g.REST_SECONDS == 2.0 and g.STEP_MIN_SECONDS == 4.0
    assert g.REST_SECONDS + g.STEP_MIN_SECONDS * len(g.STEP_DIRECTIONS) >= 18.0   # a clip of 18 s and more


# ---- the tracker on real recordings (only where MediaPipe and the data are there) ------------------------------
DATA = Path(__file__).resolve().parents[2] / "data"
VIDEO = DATA / "s02_20261117_webcam_1x_1080p" / "hand_circle_01.mp4"


@pytest.mark.skipif(not VIDEO.is_file(), reason="recorded hand video not available")
def test_tracker_finds_all_four_directions_in_a_real_plate_spinning_video():
    pytest.importorskip("mediapipe")
    cv2 = pytest.importorskip("cv2")
    from calibfreehands.capture.handtrack import HandTracker
    tracker = HandTracker()
    capture = cv2.VideoCapture(str(VIDEO))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    normals, index = [], 0
    while index < 20 * fps:
        ok, frame = capture.read()
        if not ok:
            break
        found = tracker.track(cv2.cvtColor(cv2.resize(frame, (640, 360)), cv2.COLOR_BGR2RGB), index / fps)
        if found is not None:
            normals.append(found)
        index += 1
    tracker.close()
    assert len(normals) > 0.8 * index                                # the hand is found in most pictures
    reference = np.median([o.normal for o in normals[: int(1.5 * fps)]], axis=0)
    counts = dict.fromkeys(g.STEP_DIRECTIONS, 0)
    for o in normals:
        tilt, direction = g.relative_tilt(o.normal, tuple(reference))
        for name in g.STEP_DIRECTIONS:
            if g.DirectionStep(name).accepts(tilt, direction):
                counts[name] += 1
    assert all(count > 0.05 * len(normals) for count in counts.values()), counts
