"""134: per-joint tracking (no shared plane) and per-joint tracking fused with the detector.

    python optical_flow/joint_fused.py --config configs/134_joint_fused.yaml
    python optical_flow/joint_fused.py --config ... --videos 1
    python optical_flow/joint_fused.py --config ... --results-yaml runs/134_joint_fused/<run>

The current chain carries the 21 reference joints with ONE homography per frame, so every
tracked frame is an exact image of a plane; the thumb/wrist pull that plane away from the
plane of the joints (experiments 121-129). Markers tracked point by point gave the right f.
Here the points are moved per joint instead:

  joint        optical_flow.variants.jt_track, unchanged (experiment 93): each joint is moved by
               the similarity transform of the LK features within radius_frac x hand box of it
               (widen x if too few, the whole-hand homography for that step only if still too few).
  joint_fused  the joint tracks fused with the MediaPipe detections, per joint and coordinate:
                   minimise  sum_i w_i (p_i - d_i)^2 + lam * sum_i ((p_i - p_{i-1}) - (t_i - t_{i-1}))^2
               t = joint track, d = detection (w_i = 1 where the hand is detected, else 0).
               Frame-to-frame motion follows the flow, the absolute position is held by the
               detector, so tracking drift does not accumulate. lam = fuse.lam (set before the run).

Estimation is the desk-motion estimator of experiments 127-129 (experiments.rv_run unchanged:
free_template -> tilt fixed). chain and no_thumb are not re-run; their f is read from the
results.json of the run given in compare_run (experiment 129, same videos and settings).
"""
import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import handfocal as hf                                    # noqa: E402
import optical_flow as of                                 # noqa: E402
from optical_flow import experiments as ex                # noqa: E402
from optical_flow import run_optical_flow as rof          # noqa: E402
from optical_flow.klt import edge_flags                   # noqa: E402


def fuse_series(t: np.ndarray, d: np.ndarray, w: np.ndarray, lam: float) -> np.ndarray:
    """One coordinate of one joint over consecutive frames: argmin sum w (p - d)^2 + lam sum (dp - dt)^2."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    n = len(t)
    if n == 1:
        return d.copy() if w[0] > 0 else t.copy()
    Lm = diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))
    A = diags(w + 1e-9) + lam * (Lm.T @ Lm)
    rhs = w * np.nan_to_num(d) + 1e-9 * t + lam * (Lm.T @ (Lm @ t))
    return spsolve(A.tocsc(), rhs)


def as_variant(kp: np.ndarray, ref: int, W: int, H: int, info: dict) -> dict:
    valid = np.isfinite(kp).all((1, 2))
    tb = np.full((len(kp), 4), np.nan)
    tb[valid] = np.c_[kp[valid].min(1), kp[valid].max(1)]
    edge = np.zeros(len(kp), bool)
    edge[valid] = edge_flags(tb[valid], np.ones(valid.sum(), bool), W, H)
    use = valid & ~edge
    return {"kp": kp, "box": tb, "use": use, "ref": int(ref), "size": (W, H), "info": {**info, "n_use": int(use.sum()), "n_frames": int(len(kp))}}


def jf_job(args):
    """One video: frames, MediaPipe, track -> first-pause reference -> jt_track both ways -> joint and joint_fused points."""
    e, cfg, run_root = args
    import cv2
    cv2.setNumThreads(1)
    pngs, times, tr, (W, H), tmp = ex.prepare(e, cfg, run_root)
    try:
        n = len(pngs)
        pres = np.flatnonzero(tr["present"])
        a, b = int(pres[0]), int(pres[-1])
        ref = rof.choose_reference_pose(tr, (W, H), cfg)
        kps = np.stack([of.kt_carry(tr["present"], tr["kp"][:, j, k]) for j in range(21) for k in range(2)], axis=1).reshape(n, 21, 2)
        boxes = np.stack([of.kt_carry(tr["present"], tr["box"][:, k]) for k in range(4)], axis=1)
        tk, jc = cfg["tracking"], cfg["joint_track"]
        jb = of.jt_track(pngs, kps, boxes, list(range(ref, a - 1, -1)), tk, jc, tr["kp"][ref])
        jf = of.jt_track(pngs, kps, boxes, list(range(ref, b + 1)), tk, jc, tr["kp"][ref])
        kj = np.full((n, 21, 2), np.nan)
        how = np.full((n, 21), of.JT_BROKEN)
        for src in (jb, jf):
            for i, P in src["P"].items():
                kj[i], how[i] = P, src["how"][i]
        span = np.arange(a, b + 1)
        share = {nm: float(np.mean(how[span] == code)) for nm, code in (("local", of.JT_LOCAL), ("wide", of.JT_WIDE), ("global", of.JT_GLOBAL), ("broken", of.JT_BROKEN))}
        det = np.asarray(tr["present"], bool) & np.isfinite(tr["kp"]).all((1, 2))
        lam = float(cfg["fuse"]["lam"])
        kf = np.full_like(kj, np.nan)
        for j in range(21):
            ok = np.isfinite(kj[:, j]).all(1)
            idx = np.flatnonzero(ok)
            if len(idx) == 0:
                continue
            for seg in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):      # consecutive tracked frames
                w = det[seg].astype(float)
                for k in range(2):
                    kf[seg, j, k] = fuse_series(kj[seg, j, k], tr["kp"][seg, j, k], w, lam)
        dev = np.linalg.norm(kf - kj, axis=2)[det & np.isfinite(kj).all((1, 2))]
        out = {"joint": as_variant(kj, ref, W, H, {"how_share": share}),
               "joint_fused": as_variant(kf, ref, W, H, {"how_share": share, "fused_minus_track_px_median": float(np.nanmedian(dev)) if dev.size else None})}
        lines = [f"  {e['file']}: 관절별 local {share['local']:.2f} / wide {share['wide']:.2f} / global {share['global']:.2f} / 끊김 {share['broken']:.2f}, "
                 f"사용 {out['joint']['info']['n_use']} / {out['joint_fused']['info']['n_use']} / {n}, 합친 점 - 추적점 중앙값 {out['joint_fused']['info']['fused_minus_track_px_median']:.1f} px"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out, lines


def summary(res: dict, cfg: dict, own: dict, prev: dict) -> str:
    vids = {e["file"]: e for e in cfg["videos"]}
    grp = own["groups"]
    k = f"ramp_{cfg['ramps_deg'][0]:g}"
    rf = lambda f: float(vids[f].get("ref_f_px") or cfg["ref_f"]["value"])      # noqa: E731
    src = {"chain (129)": lambda f: (prev.get(f, {}).get("chain", {}).get(k) or {}),
           "no_thumb (129)": lambda f: (prev.get(f, {}).get("no_thumb", {}).get(k) or {}),
           "joint": lambda f: (res.get(f, {}).get("joint", {}).get(k) or {}),
           "joint_fused": lambda f: (res.get(f, {}).get("joint_fused", {}).get(k) or {})}
    err = lambda f, fn: 100 * (fn(f)["f"] / rf(f) - 1) if "f" in fn(f) else np.nan      # noqa: E731
    L = [f"# {own['experiment']['name']} summary", "",
         f"**129 와 같은 책상 영상 {len(res)}개. 손 점만 바꾸고(관절별 추적, 관절별 추적 + MediaPipe 검출) 129 와 같은 추정기(경사 {cfg['ramps_deg'][0]:g}° 고정)로 추정한다. chain, no_thumb 는 129 실행 값을 그대로 가져온다. 판정 없음.**", "",
         f"- joint: jt_track(93), 반지름 {cfg['joint_track']['radius_frac']} x 손 상자, 점 {cfg['joint_track']['min_points']}개 이상, 넓힘 {cfg['joint_track']['widen']} 배.",
         f"- joint_fused: 관절별 추적의 프레임 사이 움직임 + MediaPipe 검출의 위치, lam = {cfg['fuse']['lam']:g} (실행 전에 정함).",
         f"- 비교 실행: {own['compare_run']}", "- 기준 f 는 이 파일에만. * = f 탐색 범위 끝.", "",
         "## 묶음별 오차", "", "| 묶음 | 영상 수 | 점 | 중앙값 | 절댓값 중앙값 | 최소 ~ 최대 | ±10% 안 |", "|---|---|---|---|---|---|---|"]
    med = {}
    for g, fl in grp.items():
        fl = [f for f in fl if f in res]
        for nm, fn in src.items():
            e = np.array([err(f, fn) for f in fl])
            if not np.isfinite(e).any():                    # trial run (--videos): group empty
                med[(g, nm)] = np.nan
                L.append(f"| {g} | {len(fl)} | {nm} | - | - | - | 0/{len(fl)} |")
                continue
            med[(g, nm)] = np.nanmedian(e) if np.isfinite(e).any() else np.nan
            L.append(f"| {g} | {len(fl)} | {nm} | {np.nanmedian(e):+.1f}% | {np.nanmedian(np.abs(e)):.1f}% | {np.nanmin(e):+.1f} ~ {np.nanmax(e):+.1f}% | {int((np.abs(e) <= 10).sum())}/{len(fl)} |")
    gs = list(grp)
    if len(gs) >= 2:
        L += ["", f"## 사람 간격 ({gs[1]} 중앙값 - {gs[0]} 중앙값)", "", "| 점 | 간격 |", "|---|---|"]
        for nm in src:
            L.append(f"| {nm} | {med[(gs[1], nm)] - med[(gs[0], nm)]:+.1f}%p |")
    L += ["", "## 영상별 f (오차)", "", "| 영상 | 묶음 | " + " | ".join(src) + " | 관절별 추적 방식 (local / wide / global) | 사용 프레임 (joint / fused) |", "|---|---|" + "---|" * (len(src) + 2)]
    for g, fl in grp.items():
        for f in fl:
            if f not in res:
                continue
            cells = []
            for nm, fn in src.items():
                d = fn(f)
                cells.append("-" if "f" not in d else f"{d['f']:.0f} ({err(f, fn):+.1f}%)" + ("*" if d.get("boundary") else ""))
            sh = res[f]["joint"]["info"]["how_share"]
            L.append(f"| {f} | {g} | " + " | ".join(cells) + f" | {sh['local']:.2f} / {sh['wide']:.2f} / {sh['global']:.2f} | "
                     f"{res[f]['joint']['info']['n_use']} / {res[f]['joint_fused']['info']['n_use']} |")
    L += ["", "## 한계", "", "- 경사 고정만 돌렸다(함께 추정 없음).", "- 검출기는 MediaPipe 하나만 썼다.", ""]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--videos", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--results-yaml", default=None, metavar="RUN")
    a = ap.parse_args()
    text = Path(a.config).read_text()
    own = yaml.safe_load(text)
    if a.results_yaml:
        print(ex.lm_results_yaml(hf.resolve(a.results_yaml), own))
        return 0
    cfg = rof.load_settings(own)
    cfg["videos"] = cfg["videos"] + [dict(v) for v in own.get("extra_videos", [])]
    cfg["joint_track"], cfg["fuse"] = own["joint_track"], own["fuse"]
    if a.videos:
        cfg["videos"] = cfg["videos"][:a.videos]
    run_root = Path(a.out).expanduser() if a.out else hf.resolve(own["output"]["root"]) / dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_root.mkdir(parents=True)
    if own.get("detection_cache_from"):
        shutil.copytree(hf.resolve(own["detection_cache_from"]), run_root / "detection_cache")
    for kk in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[kk] = "1"
    log = rof.log_to(run_root / "log.txt")
    log(f"joint-fused: 영상 {len(cfg['videos'])}개 → {run_root}")
    t0 = time.time()
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    vid = {}
    with ProcessPoolExecutor(max_workers=int(cfg["video_workers"]), mp_context=mp.get_context("spawn")) as pool:
        for e, (x, lines) in zip(cfg["videos"], pool.map(jf_job, [(e, cfg, str(run_root)) for e in cfg["videos"]])):
            vid[e["file"]] = x
            for s in lines:
                log(s)
    log(f"  추적: {time.time() - t0:.0f} s")
    res = ex.rv_run(cfg, vid, log)
    prev = json.loads((hf.resolve(own["compare_run"]) / "results.json").read_text())["real"]
    (run_root / "results.json").write_text(json.dumps(hf.jsonable({"real": res}), ensure_ascii=False, indent=1))
    (run_root / "summary.md").write_text(summary(res, cfg, own, prev))
    meta = hf.provenance_build(text, a.config, {"code": own.get("code"), "elapsed_s": time.time() - t0})
    (run_root / "metadata.json").write_text(json.dumps(hf.jsonable(meta), ensure_ascii=False, indent=1))
    log(f"완료 {time.time() - t0:.0f} s → {run_root}")
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
