"""137: mix 영상 전체를 한 번에 다시 실행 (영상 전체 / 앞 구간 twinkle+nod / 뒷 구간 circle).
benchmark/mix_cut.py는 수정하지 않고 cache()(손 모델로 프레임별 오른손 21점 저장)와 estimate()를 불러 쓴다.
출력 runs/mix_cut/<UTC>/results.csv 열은 136 results.csv와 같음. cut_s 출처는 cut_source.csv에 따로 기록.

    <bench venv python> tools/run_mix_cut_all.py configs/137_mix_cut_run.yaml
bench venv에 PyYAML이 없으면 --yaml-python(PyYAML 있는 python)으로 yaml만 읽는다."""
import argparse, csv, json, subprocess, sys, time
from pathlib import Path

HANDCALIB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HANDCALIB / "benchmark"))
import mix_cut  # noqa: E402  (benchmark/mix_cut.py, 그대로)


def load_yaml(path, yaml_python):
    try:
        import yaml
        return yaml.safe_load(open(path))
    except ImportError:
        out = subprocess.check_output([yaml_python, "-c",
            "import yaml,json,sys;print(json.dumps(yaml.safe_load(open(sys.argv[1]))))", str(path)])
        return json.loads(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--yaml-python", default=str(HANDCALIB.parent / ".venv/bin/python"))
    a = ap.parse_args()
    cfg = load_yaml(HANDCALIB / a.config, a.yaml_python)
    cuts_cfg = load_yaml(HANDCALIB / cfg["cuts_yaml"], a.yaml_python)["cuts"]
    cand = {}
    if cfg.get("null_cut_source"):
        for r in csv.DictReader(open(HANDCALIB / cfg["null_cut_source"])):
            cand[f"{r['session']}/{r['video']}"] = float(r["candidate_s"])
    cuts, source = {}, {}
    for key, v in cuts_cfg.items():
        if v.get("cut_s") is not None:
            cuts[key], source[key] = float(v["cut_s"]), "yaml"
        elif key in cand:
            cuts[key], source[key] = cand[key], "candidate"
        else:
            raise SystemExit(f"cut_s 없음: {key}")

    run = HANDCALIB / cfg["out_root"] / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run.mkdir(parents=True)
    (run / "config_used.json").write_text(json.dumps({"config": cfg, "cuts": cuts}, indent=1, ensure_ascii=False))
    with open(run / "cut_source.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["key", "cut_s", "source"])
        for k in sorted(cuts): w.writerow([k, cuts[k], source[k]])
    print("run dir:", run, flush=True)

    mix_cut.cache({"cuts": cuts, "data_root": cfg["data_root"], "thermal": cfg["thermal"]}, run / "cache")

    root, rows, failed = Path(cfg["data_root"]), [], []
    import numpy as np
    for key in sorted(cuts):
        sess, stem = key.split("/")
        m = json.load(open(root / sess / "session.json"))
        d = np.load(run / "cache" / sess / f"{stem}.npz")
        n = len(d["points"]); cut = int(round(cuts[key] * float(d["fps"])))
        res = {}
        for part, lo, hi in (("full", 0, n), ("cut", cut, n), ("pre", 0, cut)):
            try:
                f, det, frames = mix_cut.estimate(d["points"], d["scores"], d["size"], lo, hi)
                res[part] = (round(f, 1), det, frames)
            except Exception as e:  # calibrator 실패 = 빈칸
                det = int(sum(d["scores"][i].min() > 3 for i in range(lo, hi)))
                res[part] = ("", det, hi - lo); failed.append(f"{key} {part}: {type(e).__name__}: {e}")
        rows.append(dict(session=sess, video=stem, reference_f=m["reference_f"],
                         f_session=next(v["f"] for v in m["videos"] if v["file"].startswith(stem)),
                         f_full=res["full"][0], cut_s=cuts[key], cut_frame=cut, frames=n,
                         det_full=res["full"][1], det_cut=res["cut"][1], frames_cut=res["cut"][2],
                         f_cut=res["cut"][0], f_pre=res["pre"][0], det_pre=res["pre"][1], frames_pre=res["pre"][2]))
        print(rows[-1], flush=True)
    with open(run / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (run / "failures.txt").write_text("\n".join(failed) + "\n")
    print(f"done: {len(rows)} rows, {len(failed)} failures", flush=True)


if __name__ == "__main__":
    main()
