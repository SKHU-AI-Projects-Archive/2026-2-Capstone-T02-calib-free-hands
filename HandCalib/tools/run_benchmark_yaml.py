"""yaml 설정으로 benchmark/run_benchmark.py를 그대로 실행한다 (run_benchmark.py는 JSON 설정만 읽으므로
yaml을 JSON으로 바꿔 임시 파일로 넘김; run.json에 설정 내용이 그대로 기록됨).

    <bench venv python> tools/run_benchmark_yaml.py configs/138_benchmark_rerun_40.yaml
bench venv에 PyYAML이 없으면 --yaml-python(PyYAML 있는 python)으로 yaml만 읽는다."""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path

HANDCALIB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HANDCALIB / "benchmark"))


def load_yaml(path, yaml_python):
    try:
        import yaml
        return yaml.safe_load(open(path))
    except ImportError:
        return json.loads(subprocess.check_output([yaml_python, "-c",
            "import yaml,json,sys;print(json.dumps(yaml.safe_load(open(sys.argv[1]))))", str(path)]))


ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--yaml-python", default=str(HANDCALIB.parent / ".venv/bin/python"))
a = ap.parse_args()
cfg = load_yaml(HANDCALIB / a.config, a.yaml_python)
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
    json.dump(cfg, fh, ensure_ascii=False)
import run_benchmark  # noqa: E402  (benchmark/run_benchmark.py, 그대로)
sys.argv = ["run_benchmark.py", "--config", fh.name]
sys.exit(run_benchmark.main())
