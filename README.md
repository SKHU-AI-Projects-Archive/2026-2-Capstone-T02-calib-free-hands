# Calib-free-hands

카메라를 따로 보정하지 않고 손 영상으로 초점거리(f)를 추정해, 카메라 공간의 3D 손을 복원하는 프로젝트입니다.

## 폴더

| 경로 | 내용 |
|---|---|
| `CalibFreeHands/` | 데스크톱 앱. 설치와 실행은 [CalibFreeHands/README.md](CalibFreeHands/README.md) |
| `HandCalib/benchmark/` | 손 영상으로 f를 추정하는 `calibrator.py`와 벤치마크 도구. [README](HandCalib/benchmark/README.md) |
| `HandCalib/configs/`, `tools/`, `results/` | 벤치마크 실험 설정, 실행 도구, 결과 |
| `HandCalib/AnyCalib` | AnyCalib 서브모듈 (앱의 비교용 백엔드) |
| `streaming_test/` | 촬영용 안드로이드 앱과 PC 수신 프로그램 |
| `rgb_predictor.py`, `WiLoR/`, `models/`, `mano_data/` | 3D 손 복원 |
| `tools/strip_chumpy.py` | MANO 파일 변환 |
| `data/TalkFile_handcalib_guide.html` | 데이터 수집 가이드 원본 |

## 가중치·MANO

AnyHand/WiLoR 체크포인트는 CC-BY-NC-ND(비상업·연구 한정)이고 MANO는 MPI 라이선스상 재배포가 금지되어 있어 저장소에 넣지 않았습니다. 각자 받아 아래 위치에 놓습니다.

| 파일 | 위치 | 출처 |
|---|---|---|
| `anyhand_wilor.ckpt` | `models/` | [HF chen-si-02/AnyHand-Models](https://huggingface.co/chen-si-02/AnyHand-Models) |
| `detector.pt`, `wilor_final.ckpt` | `models/` | [HF spaces/rolpotamias/WiLoR](https://huggingface.co/spaces/rolpotamias/WiLoR) `pretrained_models/` |
| `MANO_RIGHT.pkl` | `mano_data/` | [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de) |

`MANO_RIGHT.pkl` 원본은 `python tools/strip_chumpy.py mano_data/MANO_RIGHT.pkl`로 한 번 변환해야 합니다.

앱이 WiLoR 원본 에셋을 찾는 위치(`WiLoR/pretrained_models/`)는 `CalibFreeHands/scripts/setup_model_assets.ps1`을 참고합니다.
