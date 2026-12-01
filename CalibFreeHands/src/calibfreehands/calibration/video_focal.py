"""Focal length of a video by the learned calibrators AnyCalib and GeoCalib.

Both look at single pictures: a few evenly spaced pictures of the video are given to the model one by one and the
median of the focal lengths is the video's. The capture page runs them on the calibration video of the hand (the
same video HandCalib uses), so that the program can show how the processing result changes with each focal length
(HandCalib, checkerboard, AnyCalib, GeoCalib). They run in this process (torch is part of this environment), on the
GPU when there is one and on the CPU otherwise.

GeoCalib is imported lazily: without the ``geocalib`` package the estimate fails with a readable message instead of
the program not starting. Its weights (about 110 MB) are downloaded on first use and cached by torch.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

SAMPLES = 8
Progress = Callable[[int, int], None]


class FocalEstimateError(RuntimeError):
    """The estimate could not be made; ``str(error)`` is a message for the user."""


@dataclass(frozen=True)
class FocalEstimate:
    name: str
    focal_px: float
    per_picture: tuple[float, ...] = field(default_factory=tuple)
    seconds: float = 0.0
    device: str = ""


def sample_pictures(video: Path, count: int = SAMPLES) -> list[np.ndarray]:
    """``count`` evenly spaced pictures of the video as RGB arrays (the middle part: the first and last seconds
    often show the hand arriving and leaving)."""
    import cv2
    capture = cv2.VideoCapture(str(video))
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            raise FocalEstimateError("The video has no readable pictures.")
        indices = sorted({int(total * (0.1 + 0.8 * k / max(1, count - 1))) for k in range(count)})
        pictures = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, min(index, total - 1))
            ok, frame = capture.read()
            if ok:
                pictures.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if not pictures:
        raise FocalEstimateError("The video has no readable pictures.")
    return pictures


def default_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


class GeoCalibBackend:
    """GeoCalib (ECCV 2024) with the pinhole weights: one focal for the whole picture."""

    name = "GeoCalib"

    def __init__(self, device: str | None = None) -> None:
        self.device = device or default_device()
        self._model = None

    def load(self) -> None:
        try:
            import torch
            from geocalib import GeoCalib
        except ImportError as exc:
            raise FocalEstimateError("GeoCalib is not installed in this environment "
                                     "(pip install git+https://github.com/cvg/GeoCalib).") from exc
        try:
            self._model = GeoCalib().to(torch.device(self.device))
        except Exception as exc:  # noqa: BLE001 - mostly: the weights could not be downloaded
            raise FocalEstimateError(f"GeoCalib could not be loaded ({type(exc).__name__}). "
                                     "Its weights are downloaded on first use: is there an internet connection?"
                                     ) from exc

    def estimate_focal(self, image_rgb: np.ndarray) -> float:
        if self._model is None:
            self.load()
        import torch
        picture = torch.as_tensor(np.array(image_rgb, copy=True), dtype=torch.float32, device=self.device)
        picture = picture.permute(2, 0, 1) / 255.0
        with torch.no_grad():
            camera = self._model.calibrate(picture)["camera"]
        return float(camera.f.detach().cpu().numpy().ravel()[0])


def make_backend(name: str, device: str | None = None):
    """The backend for ``"anycalib"`` or ``"geocalib"``."""
    device = device or default_device()
    if name == "anycalib":
        from .anycalib_backend import AnyCalibBackend
        return AnyCalibBackend(device=device)
    if name == "geocalib":
        return GeoCalibBackend(device=device)
    raise ValueError(f"unknown calibrator: {name}")


def estimate_video_focal(name: str, pictures: list[np.ndarray], *, backend=None, progress: Progress | None = None,
                         cancelled: Callable[[], bool] | None = None) -> FocalEstimate:
    """Median focal (px) of the pictures by the calibrator ``name`` (``"anycalib"`` or ``"geocalib"``)."""
    started = time.monotonic()
    backend = backend or make_backend(name)
    values = []
    for index, picture in enumerate(pictures):
        if cancelled and cancelled():
            raise InterruptedError("cancelled")
        try:
            values.append(float(backend.estimate_focal(picture)))
        except FocalEstimateError:
            raise
        except RuntimeError as exc:
            raise FocalEstimateError(f"{getattr(backend, 'name', name)} failed: {exc}") from exc
        if progress:
            progress(index + 1, len(pictures))
    good = [v for v in values if v == v and 0 < v < 1e6]
    if not good:
        raise FocalEstimateError(f"{getattr(backend, 'name', name)} returned no usable focal length.")
    return FocalEstimate(getattr(backend, "name", name), float(statistics.median(good)), tuple(good),
                         time.monotonic() - started, getattr(backend, "device", ""))
