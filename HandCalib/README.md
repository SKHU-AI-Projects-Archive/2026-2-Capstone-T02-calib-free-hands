# HandCalib

손 영상으로 카메라 초점거리를 추정합니다. 추정 코드는 [benchmark/calibrator.py](benchmark/calibrator.py)이고, 사용법은 [benchmark/README.md](benchmark/README.md)에 있습니다. 명령은 `HandCalib/`에서 실행합니다.

## 실험

| 설정 | 내용 | 실행 코드 |
|---|---|---|
| `configs/benchmark.json` | 전체 벤치마크 | `benchmark/run_benchmark.py` |
| `configs/138_benchmark_rerun_40.yaml` | 40개 세션 손 영상 320개의 f 재추정 (논문 f) | `tools/run_benchmark_yaml.py` |
| `configs/135_template_check.json` | 손 템플릿 확인 | `benchmark/template_check.py` |
| `configs/136_mix_cut.json` | mix 영상 구간 분할 (24개) | `benchmark/mix_cut.py` |
| `configs/mix_cut_candidates.yaml` | mix 분할 시점 후보 제안 | `tools/mix_cut_candidates.py` |
| `configs/137_mix_cut_all.yaml`, `configs/137_mix_cut_run.yaml` | mix 구간 분할 (80개) | `tools/run_mix_cut_all.py` |
| `configs/diagnose_outliers.yaml` | 오차가 큰 영상 진단 | `benchmark/diagnose_outliers.py` |

데이터(`/public/data/handcalib_data`)와 실행 출력(`runs/`, `outputs/`)은 저장소에 없습니다.
