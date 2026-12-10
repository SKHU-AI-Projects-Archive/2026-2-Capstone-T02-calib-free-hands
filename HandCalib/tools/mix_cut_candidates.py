"""137 보조: cut_s가 null인 mix 영상마다 circle 시작 후보(duration - circle_len)를 정하고,
후보 ±window_s를 step_s 간격으로 뽑은 프레임을 타임스탬프와 함께 한 장의 격자 이미지로 저장한다.
사용: python tools/mix_cut_candidates.py configs/mix_cut_candidates.yaml"""
import csv, sys
from pathlib import Path
import cv2, numpy as np, yaml

cfg = yaml.safe_load(open(sys.argv[1]))
cuts = yaml.safe_load(open(cfg["cuts_yaml"]))["cuts"]
root, out = Path(cfg["data_root"]), Path(cfg["out_dir"])
out.mkdir(parents=True, exist_ok=True)
rows = []
for key, v in cuts.items():
    if v.get("cut_s") is not None:
        continue
    sess, stem = key.split("/")
    path = next((root / sess).glob(f"{stem}.*"))
    dur = float(v["duration_s"])
    cand = round((dur - cfg["circle_len_s"]) * 2) / 2
    n = int(round(cfg["window_s"] / cfg["step_s"]))
    ts = [cand + i * cfg["step_s"] for i in range(-n, n + 1)]
    ts = [t for t in ts if 0 <= t < dur]
    cap = cv2.VideoCapture(str(path))
    tiles = []
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        h = int(fr.shape[0] * cfg["thumb_w"] / fr.shape[1])
        fr = cv2.resize(fr, (cfg["thumb_w"], h))
        lab = f"{t:.1f}s" + (" *" if t == cand else "")
        cv2.putText(fr, lab, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6)
        cv2.putText(fr, lab, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255) if t == cand else (255, 255, 255), 2)
        tiles.append(fr)
    cap.release()
    c = cfg["grid_cols"]
    while len(tiles) % c:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + c]) for i in range(0, len(tiles), c)])
    img = out / f"{sess}_{stem}.jpg"
    cv2.imwrite(str(img), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    rows.append({"session": sess, "video": stem, "path": str(path), "duration_s": dur,
                 "candidate_s": cand, "window_start_s": ts[0], "window_end_s": ts[-1], "image": str(img)})
with open(out / "candidates.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(len(rows), "videos ->", out)
