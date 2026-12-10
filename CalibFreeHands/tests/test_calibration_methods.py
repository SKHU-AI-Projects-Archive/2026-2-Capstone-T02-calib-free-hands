"""The calibration methods behind the capture page: the checkerboard (really calibrated from a video), AnyCalib and
GeoCalib on pictures of a video, and the record of the takes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from calibfreehands.calibration import video_focal as vf
from calibfreehands.capture.boardtrack import find_board
from calibfreehands.capture.history import History
from calibfreehands.handcalib import HandCalibError, estimate_focal
from calibfreehands.handcalib.runner import default_python, repo_root

cv2 = pytest.importorskip("cv2")

TRUE_FOCAL = 1000.0
SIZE = (1280, 720)


# ---- a checkerboard film with a known focal length ---------------------------------------------------------------
def board_picture(rx_deg: float, ry_deg: float, distance: float = 0.55, focal: float = TRUE_FOCAL) -> np.ndarray:
    """The 8x8 checkerboard (squares of 3 cm) seen by a pinhole camera of the given focal length, tilted."""
    squares, square_m, px = 8, 0.03, 64
    pattern = np.zeros((squares * px, squares * px), np.uint8)
    for i in range(squares):
        for j in range(squares):
            if (i + j) % 2 == 0:
                pattern[i * px:(i + 1) * px, j * px:(j + 1) * px] = 255
    pattern = cv2.copyMakeBorder(pattern, px, px, px, px, cv2.BORDER_CONSTANT, value=255)  # white margin
    half = squares * square_m / 2
    rx, ry = np.radians(rx_deg), np.radians(ry_deg)
    rot_x = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    rot_y = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    rotation = rot_y @ rot_x
    k = np.array([[focal, 0, SIZE[0] / 2], [0, focal, SIZE[1] / 2], [0, 0, 1]])
    pattern_to_board = np.array([[square_m / px, 0, -half - square_m], [0, square_m / px, -half - square_m], [0, 0, 1]])
    pose = np.column_stack([rotation[:, 0], rotation[:, 1], [0, 0, distance]])
    homography = k @ pose @ pattern_to_board
    picture = cv2.warpPerspective(pattern, homography, SIZE, flags=cv2.INTER_LINEAR, borderValue=128)
    return cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR)


def write_board_video(path: Path, frames: int = 60) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, SIZE)
    for k in range(frames):
        angle = 2 * np.pi * k / 30  # a slow circle of tilts, 30 degrees
        writer.write(board_picture(30 * np.sin(angle), 30 * np.cos(angle)))
    writer.release()
    return path


def test_find_board_sees_a_checkerboard_and_not_a_blank_picture():
    rgb = cv2.cvtColor(cv2.resize(board_picture(10, 10), (640, 360)), cv2.COLOR_BGR2RGB)
    assert find_board(rgb) is True
    assert find_board(np.full((360, 640, 3), 128, np.uint8)) is False


needs_bench = pytest.mark.skipif(
    not default_python().is_file() or not (repo_root() / "HandCalib" / "benchmark" / "calibrator.py").is_file(),
    reason="HandCalib's environment (.venv_bench) is not available")


@needs_bench
def test_the_checkerboard_video_is_really_calibrated(tmp_path):
    """Not a renamed hand estimate: HandCalib's calibrator in checkerboard mode finds the true focal length of a
    synthetic camera (1000 px) from a video of a tilted checkerboard."""
    video = write_board_video(tmp_path / "checkerboard.mp4")
    seen = []
    result = estimate_focal(video, target="checkerboard", progress=lambda stage, c, t: seen.append((c, t)))
    assert result.focal_px == pytest.approx(TRUE_FOCAL, rel=0.03)
    assert result.observations >= 15 and result.frames == 20  # every third picture of 60 was looked at
    assert seen and seen[-1][1] == 60


@needs_bench
def test_a_video_without_a_checkerboard_is_refused_with_a_clear_message(tmp_path):
    video = tmp_path / "blank.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, SIZE)
    for _ in range(30):
        writer.write(np.full((SIZE[1], SIZE[0], 3), 128, np.uint8))
    writer.release()
    with pytest.raises(HandCalibError) as error:
        estimate_focal(video, target="checkerboard")
    assert error.value.kind == "board_not_detected" and "checkerboard" in str(error.value)


def test_an_unknown_target_is_refused(tmp_path):
    with pytest.raises(ValueError):
        estimate_focal(tmp_path / "x.mp4", target="face")


# ---- AnyCalib and GeoCalib on the pictures of a video --------------------------------------------------------------
class FakeBackend:
    name = "Fake"
    device = "cpu"

    def __init__(self, values):
        self.values, self.seen = list(values), []

    def estimate_focal(self, picture):
        self.seen.append(picture.shape)
        value = self.values.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


def test_the_median_of_the_pictures_is_the_focal_of_the_video():
    pictures = [np.zeros((4, 4, 3), np.uint8)] * 5
    steps = []
    estimate = vf.estimate_video_focal("anycalib", pictures, backend=FakeBackend([1500, 1600, 1550, 9000, 1580]),
                                       progress=lambda c, t: steps.append((c, t)))
    assert estimate.focal_px == 1580 and len(estimate.per_picture) == 5 and steps[-1] == (5, 5)  # an outlier is outvoted
    assert estimate.name == "Fake" and estimate.seconds >= 0


def test_nan_and_nonsense_values_are_ignored_and_nothing_usable_is_an_error():
    pictures = [np.zeros((4, 4, 3), np.uint8)] * 3
    ok = vf.estimate_video_focal("geocalib", pictures, backend=FakeBackend([float("nan"), 1700, -3]))
    assert ok.focal_px == 1700
    with pytest.raises(vf.FocalEstimateError, match="no usable focal length"):
        vf.estimate_video_focal("geocalib", pictures, backend=FakeBackend([float("nan"), 0, -1]))


def test_a_runtime_error_of_the_model_becomes_a_readable_error():
    with pytest.raises(vf.FocalEstimateError, match="Fake failed: out of memory"):
        vf.estimate_video_focal("anycalib", [np.zeros((2, 2, 3), np.uint8)],
                                backend=FakeBackend([RuntimeError("out of memory")]))


def test_cancelling_stops_the_estimate():
    with pytest.raises(InterruptedError):
        vf.estimate_video_focal("anycalib", [np.zeros((2, 2, 3), np.uint8)] * 3, backend=FakeBackend([1, 2, 3]),
                                cancelled=lambda: True)


def test_geocalib_missing_is_explained_not_crashed(monkeypatch):
    monkeypatch.setitem(sys.modules, "geocalib", None)  # "import geocalib" raises ImportError
    with pytest.raises(vf.FocalEstimateError, match="GeoCalib is not installed"):
        vf.GeoCalibBackend(device="cpu").estimate_focal(np.zeros((8, 8, 3), np.uint8))


def test_the_backends_are_found_by_name():
    assert vf.make_backend("geocalib", "cpu").name == "GeoCalib"
    assert vf.make_backend("anycalib", "cpu").name == "AnyCalib"
    with pytest.raises(ValueError):
        vf.make_backend("magic")


def test_pictures_are_taken_evenly_from_the_middle_of_the_video(tmp_path):
    video = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for k in range(100):
        writer.write(np.full((48, 64, 3), k * 2, np.uint8))
    writer.release()
    pictures = vf.sample_pictures(video, 8)
    assert len(pictures) == 8 and pictures[0].shape == (48, 64, 3)
    means = [float(p.mean()) for p in pictures]
    assert means == sorted(means) and means[0] > 15 and means[-1] < 185  # not the first and the last tenth
    with pytest.raises(vf.FocalEstimateError):
        vf.sample_pictures(tmp_path / "missing.mp4")


@pytest.mark.skipif(not vf.default_device() == "cuda" and not __import__("importlib").util.find_spec("geocalib"),
                    reason="GeoCalib is not installed")
def test_geocalib_and_anycalib_run_on_a_real_picture():
    """The real models on one picture (weights are cached after the first run): a focal of the right order."""
    picture = cv2.cvtColor(board_picture(0, 0, distance=0.9), cv2.COLOR_BGR2RGB)
    for name in ("anycalib", "geocalib"):
        estimate = vf.estimate_video_focal(name, [picture])
        assert 300 < estimate.focal_px < 6000, (name, estimate)


# ---- the record ---------------------------------------------------------------------------------------------------
def test_history_is_kept_between_runs_and_ignores_a_broken_file(tmp_path):
    path = tmp_path / "captures" / "history.json"
    history = History(path)
    history.add("calibration", "kitchen", tmp_path / "captures" / "kitchen" / "calibration.mp4", "600 frames")
    history.add("work", "kitchen", tmp_path / "captures" / "kitchen" / "work_01.mp4", "300 frames", "f = 880 px")
    again = History(path)
    assert [e.kind for e in again.entries] == ["calibration", "work"] and again.newest_first()[0].note == "f = 880 px"
    assert again.entries[0].stamp.year >= 2026

    path.write_text("{ not json", encoding="utf-8")
    assert History(path).entries == []
    path.write_text('[{"kind": "work"}, {"time": "2026-01-01T00:00:00", "kind": "nope", "folder": "a", "file": "b"}]',
                    encoding="utf-8")
    assert History(path).entries == []  # lines that are not takes are skipped, the program still starts


def test_renaming_a_session_folder_updates_the_record(tmp_path):
    captures = tmp_path / "captures"
    history = History(captures / "history.json")
    history.add("calibration", "20261127_101500", captures / "20261127_101500" / "calibration.mp4")
    history.add("work", "other", captures / "other" / "work_01.mp4")
    history.rename_folder("20261127_101500", "kitchen", captures)
    assert [(e.folder, Path(e.file).parent.name) for e in History(captures / "history.json").entries] == \
        [("kitchen", "kitchen"), ("other", "other")]
