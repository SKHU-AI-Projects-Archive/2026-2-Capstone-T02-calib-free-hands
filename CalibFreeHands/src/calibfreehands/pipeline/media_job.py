"""One video through the comparison pipeline into result bundles (``.cfh`` files), without any window.

This is the heavy part of "Process": read the video, run every configuration (a focal length and a reconstruction
model), and pack each result into a bundle. The window (``app/main.py``) calls it for the local run and the server
(``calibfreehands.remote.server``) calls it for a video that a client uploaded: the same code, so a result made on the
server is the result the local program would have made.

Everything that a test or another caller may want to replace is a parameter (``runner``, ``probe``, ``frame_source``,
``choose``, ``hasher``, ``bundle_writer``); by default the real ones are used.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Callable


def plan_destinations(configuration, stem: str, configurations, output_base: Path, collision_policy: str, choose=None) -> list:
    """The file each configuration's result goes to (``None``: skipped by the collision policy), one entry per
    configuration, in order. Two configurations never get the same file."""
    from calibfreehands.export.paths import choose_output_file, result_filename

    choose = choose or choose_output_file
    output_base = Path(output_base)
    destinations, reserved = [], set()
    for item in configurations:
        calibration = configuration.calibration_models[item.calibration_model_id]
        reconstruction = configuration.reconstruction_models[item.reconstruction_model_id]
        filename = result_filename(stem, calibration.display_name, reconstruction.display_name,
                                   item.reference_focal_px)
        destination = choose(output_base, filename, collision_policy)
        if destination is not None and destination in reserved:
            index = 1
            while (output_base / f"{Path(filename).stem}_{index}{Path(filename).suffix}") in reserved or (
                    output_base / f"{Path(filename).stem}_{index}{Path(filename).suffix}").exists():
                index += 1
            destination = output_base / f"{Path(filename).stem}_{index}{Path(filename).suffix}"
        if destination is not None:
            reserved.add(destination)
        destinations.append(destination)
    return destinations


def finalize_path(destination: Path, output_base: Path, collision_policy: str, choose=None) -> Path | None:
    """Where a finished result is written: the planned file, unless something appeared there meanwhile (then the
    collision policy decides: ``None`` = leave it, a new name, or an error)."""
    from calibfreehands.export.paths import choose_output_file

    choose = choose or choose_output_file
    final_path = Path(destination)
    if final_path.exists() and collision_policy != "overwrite":
        if collision_policy == "skip":
            return None
        if collision_policy == "auto_rename":
            return choose(Path(output_base), final_path.name, "auto_rename")
        raise FileExistsError(f"result appeared during processing; refusing to overwrite: {final_path}")
    return final_path


def process_media_to_bundles(
    configuration,
    root: Path,
    input_path: Path,
    configurations,
    *,
    preset_id: str | None,
    output_base: Path,
    collision_policy: str,
    sampling_mode: str,
    sample_count: int,
    aggregation: str,
    preserve_audio: bool,
    report: Callable[[int, int, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    stage_label: Callable[[str], str] | None = None,
    written: list | None = None,
    source_label: str | None = None,
    runner=None,
    probe=None,
    frame_source=None,
    choose=None,
    hasher=None,
    bundle_writer=None,
):
    """Process ``input_path`` once per configuration. Returns ``(bundle_paths, session)``; ``((), None)`` when every
    result file is skipped by the collision policy. ``written`` (a list) receives ``(configuration_id, path)`` for
    every bundle, in order. ``report(current, total, stage)`` tells the progress; ``cancelled()`` is asked often.
    ``source_label`` is the path to write as the source in the bundles when the file here is only a copy."""
    from calibfreehands.export.paths import choose_output_file
    from calibfreehands.media.frames import VideoFrameSource
    from calibfreehands.media.probe import probe_media
    from calibfreehands.pipeline.comparison import process_comparison_session
    from calibfreehands.pipeline.provenance import sha256_file
    from calibfreehands.pipeline.result_bundle import write_result_bundle

    runner = runner or process_comparison_session
    probe = probe or probe_media
    frame_source = frame_source or VideoFrameSource
    choose = choose or choose_output_file
    hasher = hasher or sha256_file
    bundle_writer = bundle_writer or write_result_bundle
    input_path, output_base = Path(input_path), Path(output_base)
    is_cancelled = cancelled or (lambda: False)
    label = stage_label or (lambda stage: stage)

    def say(current: int, total: int, stage: str) -> None:
        if report is not None:
            report(current, total, stage)

    info = probe(input_path)
    if info.width is None or info.height is None:
        raise RuntimeError(f"Media dimensions are unavailable: {input_path.name}")
    say(1, 1, "Preparing media")
    say(1, 1, "Hashing source media")
    source_sha256 = hasher(input_path)
    say(1, 1, "Reading video")
    # Not decoded into memory: every processing pass decodes the video again, so a long take needs about
    # one frame of RAM instead of ~6 MB per frame (a 20 s 1080p clip would take 3.7 GB).
    frames = frame_source(input_path, info.width, info.height, info.frame_rate)
    if is_cancelled():
        raise InterruptedError("Queue processing cancelled while reading the video")
    if not len(frames):
        raise RuntimeError(f"No frames could be read from {input_path.name}")
    destinations = plan_destinations(configuration, input_path.stem, configurations, output_base, collision_policy,
                                     choose)
    active_configurations = [item for item, destination in zip(configurations, destinations) if destination is not None]
    if not active_configurations:
        say(1, 1, "All result files skipped")
        return (), None
    settings = {
        "sampling_mode": sampling_mode, "sample_count": sample_count, "aggregation": aggregation,
        "preserve_audio": preserve_audio, "input_path": str(input_path), "preset_id": preset_id,
        "fps": info.frame_rate or 30.0, "create_preview": False, "source_media_sha256": source_sha256,
    }

    def progress(stage, current, total):
        say(current, total, label(stage))

    bundle_paths = []
    mano_hashes = {}
    with tempfile.TemporaryDirectory(prefix="calibfreehands-") as working_directory:
        working_directory = Path(working_directory)
        session = runner(
            frames, active_configurations, configuration, root, working_directory, settings, progress, is_cancelled,
        )
        destination_by_id = {item.id: destination for item, destination in zip(configurations, destinations)}
        for item in active_configurations:
            if is_cancelled():
                raise InterruptedError("Queue processing cancelled while packaging results")
            record = session.final_results[item.id]
            run_path = working_directory / record["run_json"]
            run_metadata = json.loads(run_path.read_text(encoding="utf-8"))
            calibration = session.calibration_results[record["calibration_result_id"]]
            pose = session.raw_pose_results[item.reconstruction_model_id]
            mano_provenance = {}
            for hand, asset_path in pose.get("mano_assets", {}).items():
                asset = Path(asset_path)
                if hand not in mano_hashes:
                    mano_hashes[hand] = hasher(asset) if asset.is_file() else None
                mano_provenance[hand] = {"path": str(asset), "sha256": mano_hashes[hand]}
            model_calibration = configuration.calibration_models[item.calibration_model_id]
            model_reconstruction = configuration.reconstruction_models[item.reconstruction_model_id]
            metadata = {
                "application_version": "0.1.0", "source_media_name": input_path.name,
                # a video that came from a client is named by the path on the client's computer
                "source_media_path": source_label or str(input_path.resolve()), "source_media_sha256": source_sha256,
                "image_size": {"width": info.width, "height": info.height},
                "calibration_model_id": item.calibration_model_id,
                "calibration_display_name": model_calibration.display_name,
                "reconstruction_model_id": item.reconstruction_model_id,
                "reconstruction_display_name": model_reconstruction.display_name,
                "configuration_id": item.id, "configuration_name": item.name,
                "reference_configuration_id": session.reference_configuration_id,
                "focal_px": float(record["focal_px"]), "sampling_mode": sampling_mode,
                "sample_count": int(sample_count), "aggregation": aggregation,
                "coordinate_system": run_metadata.get("coordinate_system", "camera_space"),
                "unit": run_metadata.get("unit", "metre"),
                "principal_point_applied": run_metadata.get("applied_camera_parameters", {}).get(
                    "principal_point_applied", False),
                "distortion_applied": run_metadata.get("applied_camera_parameters", {}).get(
                    "distortion_applied", False),
                "calibration_provenance": calibration.get("metadata", {}),
                "reconstruction_checkpoint": pose.get("checkpoint"),
                "reconstruction_checkpoint_sha256": pose.get("checkpoint_sha256"),
                "mano_provenance": mano_provenance, "run_provenance": run_metadata,
            }
            final_path = finalize_path(destination_by_id[item.id], output_base, collision_policy, choose)
            if final_path is None:
                continue
            path = bundle_writer(working_directory / record["path"], metadata, final_path)
            bundle_paths.append(path)
            if written is not None:
                written.append((item.id, Path(path)))
            if is_cancelled():
                raise InterruptedError("Queue processing cancelled after atomically writing a result")
    return tuple(bundle_paths), session
