# CalibFreeHands UX / 결과 / 비교 사양서

**상태:** 다음 마일스톤을 위한 확정된 구현 계약  
**저장소:** `D:\2026-2-Capstone-T02-calib-free-hands`  
**애플리케이션 루트:** `CalibFreeHands/`  
**작업 브랜치:** `CalibFreeHands`

**현재 구현 상태**
- Milestone A — 구현 및 수동 검증 완료
- Milestone B — 구현 및 수동 검증 완료
- Milestone C-1 — 구현 완료, Fix Pass 이후 수동 승인 완료
- Milestone C-2A — 구현 완료, 자동화 테스트 통과 — Metric Engine
- Milestone C-2B — 기반 체크포인트 저장 완료, 다음은 Presentation Redesign
- 이후: Milestone D — Calibration 모델 확장
- 그 다음: Milestone E — 성능 / 패키징

---

# C-2A 구현 상태

Qt에 의존하지 않는 기준 지표 엔진은 원본 `frame_indices`와 왼손/오른손 슬롯을 기준으로 canonical 결과를 정렬하고, 검출되지 않았거나 유한하지 않은(non-finite) 관절 쌍은 건너뛰며, 공간 오차를 밀리미터 단위로 보고한다. 이 엔진은 관절별 오차, 손목 오차, 보정 없는 카메라 공간 MPJPE, 중앙값/최댓값/RMSE, 깊이 편향(depth bias), 호환되는 배열이 있을 때의 translation 오차, 카메라-손목 거리를 분모로 하는 상대 손목 오차, MANO face가 일치할 때의 카메라 공간 MPVPE, 보조 지표인 PA-MPJPE/PA-MPVPE similarity 정렬을 구현한다. 원본 결과 배열은 수정하지 않는다.

F@5/F@15, AUC-J/AUC-V, MPFJE/MPFVE, Jitter, RTE는 계속 `PROTOCOL_PENDING` 상태이다. 공식 WiLoR 프로젝트와 논문은 벤치마크 지표를 보고하지만, 이 구현은 애플리케이션이 저장하는 카메라 공간 Reference 데이터와 호환되는 재현 가능한 프로토콜을 아직 확립하지 못했다. [공식 WiLoR 저장소](https://github.com/rolpotamias/WiLoR)와 [CVPR 2025 논문](https://openaccess.thecvf.com/content/CVPR2025/html/Potamias_WiLoR_End-to-end_3D_Hand_Localization_and_Reconstruction_in-the-wild_CVPR_2025_paper.html)을 참고한다.

---

# 1. 목적

CalibFreeHands는 서로 다른 카메라 보정(calibration) 방법이 복원된 3D 손에 어떤 영향을 주는지 비교하는 Windows용 연구/데모 애플리케이션이다.

사용자 관점의 연구 질문은 다음과 같다.

> 동일한 RGB 미디어와 동일한 손 복원 모델을 사용할 때, 카메라 focal/보정 출처가 바뀌면 결과로 얻는 3D 손은 얼마나 달라지는가?

애플리케이션은 다음을 지원해야 한다.

1. 하나 또는 여러 미디어 파일 처리;
2. 하나의 미디어 파일을 여러 Calibration/Reconstruction 구성으로 처리;
3. 구성마다 사용자에게 보이는 `.cfh` 결과 하나씩 저장;
4. 같은 원본에서 나온 여러 결과를 다시 열기;
5. 결과 하나를 Reference로 선택;
6. 나머지 모든 결과를 해당 Reference와 수치적·시각적으로 비교;
7. Viewer 실행 중 표시되는 지표 변경;
8. 두세 개에 그치지 않고 현실적으로 가능한 수의 결과 표시;
9. 과학적 원본 좌표를 보존하면서 유연한 시각화 허용.

---

# 2. 과학적 용어

## 2.1 체커보드는 Reference이며, 자동으로 true GT가 되지 않는다

코드, UI, 문서, 파일에서 권장하는 용어는 다음과 같다.

```text
Reference
Checkerboard Reference
Reference 3D
```

체커보드로 보정한 focal/결과는 실험을 위한 **가정된 reference**로 취급할 수 있다.

다음과 같이 자동으로 주장하지 않는다.

```text
true 3D Ground Truth
mocap Ground Truth
absolute Ground Truth
```

단, 실험이 실제로 그러한 데이터를 제공하는 경우는 예외이다.

비공식 발표에서는 팀이 체커보드 결과를 실용적인 GT/reference라고 설명할 수 있으나, 구현상 용어는 `Reference`로 유지한다.

---

# 3. 과학적 계약 유지

다음 기존 동작은 확정되어 있다.

Focal 전파:

```text
tz_new = tz_source * target_focal / source_focal
```

- 카메라 translation X 변경 없음
- 카메라 translation Y 변경 없음
- 카메라 translation Z는 focal 비율로 재조정

최종 카메라 공간 관절:

```text
keypoints_3d_relative + corrected_translation
```

최종 카메라 공간 MANO 정점:

```text
vertices_relative + corrected_translation
```

좌표 규약:

```text
X = image right
Y = image down
Z = camera forward
unit = metre
```

`RAW_TO_VIEW`는 표시 전용이다.

검출되지 않은 손:

```text
detected = false
coordinates = NaN
```

플롯이 시각적으로 더 비슷해 보이도록 과학적 원본 데이터를 변경하지 않는다.

---

# 4. 내부 재사용 의무 유지

Calibration과 Reconstruction은 계속 분리한다.

예시:

```text
Checkerboard Reference + Original WiLoR
Original AnyCalib      + Original WiLoR
Fine-tuned AnyCalib    + Original WiLoR
Original GeoCalib      + Original WiLoR
HandCalib              + Original WiLoR
```

같은 원본 미디어에 대해서는 과학적으로 타당한 경우 항상 같은 Reconstruction 백엔드/변형을 재사용해야 한다.

다중 calibration 비교에서 동일한 원본 WiLoR 추론을 Calibration 구성마다 반복 실행해서는 안 된다.

개념도:

```text
RGB media
 ├─ Calibration backend(s)
 │      ↓
 │  CalibrationResult(s)
 │
 └─ Reconstruction backend(s)
        ↓
     RawPoseResult(s)

CalibrationResult + RawPoseResult
             ↓
       CanonicalResult
             ↓
          .cfh
```

---

# 5. 입력 / 대기열 / 결과 동작

다음 Milestone A/B 결정은 확정되어 있다.

## 5.1 주요 컨트롤

```text
Open...
Remove
Clear
Start Processing
View Results...
Cancel
```

## 5.2 대기열

`Start Processing`은 전체 대기열을 순차적으로 처리한다.

상태:

```text
Waiting
Processing
Completed
Failed
Cancelled
```

## 5.3 결과 단위

사용자에게 보이는 결과 하나는 다음과 같다.

> 원본 미디어 하나 + Calibration 모델 하나 + Reconstruction 모델 하나 = `.cfh` 하나

예시:

```text
1_insert__Original-AnyCalib__Original-WiLoR.cfh
1_insert__Original-GeoCalib__Original-WiLoR.cfh
```

Checkerboard Reference에는 사용자가 지정한 focal이 포함된다.

```text
1_insert__Checkerboard-Reference-1200px__Original-WiLoR.cfh
1_insert__Checkerboard-Reference-1280.5px__Original-WiLoR.cfh
```

학습 기반 Calibration 모델이 예측한 focal 값은 파일 이름에 넣지 않는다.

---

# 6. `.cfh` 동작

`.cfh`는 계속 ZIP 호환의, 사용자에게 보이는 결과 bundle이다.

개념상 최소 구성:

```text
result.npz
metadata.json
```

원본 미디어는 포함(embed)하지 않고 참조한다.

최소한 다음을 저장한다.

```text
source_media_name
source_media_path
source_media_sha256
```

SHA256이 동일 원본 여부를 판단하는 기준이다.

원본 미디어가 없어도 저장된 3D 데이터는 열려야 한다.

---

# 7. Preset 시스템

Preset 시스템은 계속 다음과 같다.

```text
Built-in Preset
User Preset
Custom (unsaved)
```

User Preset은 연구 처리 설정만 저장한다.

- 구성 행
- 행 이름
- Calibration 모델 ID
- Reconstruction 모델 ID
- 해당하는 경우 Reference Focal
- Sampling
- Sample count
- Aggregation

다음은 저장하지 않는다.

- Theme
- Language
- 출력 경로
- Viewer 색상
- 창 위치/크기

Preset 동작:

```text
Save Preset...
Manage Presets...
Import Preset...
Export Preset...
Set as Default
```

수정된 User Preset은 원본 출처를 기억하므로, 사용자가 명시적으로 다음을 선택할 수 있다.

```text
Overwrite
Save As...
Cancel
```

Built-in preset은 덮어쓸 수 없다.

---

# 8. Comparison Viewer — 전체 목적

Comparison Viewer는 단순한 시각화 도구가 아니다.

주된 목적은 다음과 같다.

> **여러 3D 복원 결과가 선택한 Reference와 시각적으로, 그리고 정량적으로 어떻게 다른지 보여 주는 시연/연구용 대시보드.**

Viewer는 다음을 지원해야 한다.

- 원본 비디오/이미지 하나;
- 같은 원본에서 나온 N개의 선택된 `.cfh` 결과;
- 실행 중 선택 가능한 Reference 결과;
- 실행 중 선택 가능한 지표;
- Overlay 시각화;
- Split/적응형 다중 패널 시각화;
- 선택적인 분리/별도 창;
- 표시 변경 시 추론 재실행 없음.

---

# 9. N개 결과 요구 사항

Comparison Viewer를 정확히 다음 개수로 하드코딩하지 않는다.

```text
2 results
3 results
```

다음과 같은 N개 결과를 위해 설계해야 한다.

```text
N results
```

예시:

```text
2
3
4
5
```

현실적인 UI 한계 내에서 더 많은 수에서도 동작해야 한다.

선택한 결과 파일의 수가 결과 뷰의 수를 결정한다.

---

# 10. Overlay 모드

Overlay는 개념적으로 계속 다음과 같다.

```text
┌────────────────────┬────────────────────────────┐
│ Original media     │ Overlaid 3D results       │
└────────────────────┴────────────────────────────┘
```

선택한 모든 결과의 손은 같은 과학적 카메라 공간 좌표계에 놓인다.

결과별로 임의의 translation이나 scale을 도입하지 않는다.

---

# 11. Split / 적응형 그리드 모드

Split 모드에서도 원본 미디어가 계속 보여야 한다.

Split이 원본을 없애고 3D 뷰만 보여 주던 이전 동작은 허용되지 않는다.

결과가 적을 때:

```text
Original media | Reference 3D | Result B 3D | Result C 3D
```

결과가 많을 때는 모든 패널을 극단적으로 좁은 한 줄에 억지로 넣지 말고 적응형 그리드를 사용한다.

예시:

```text
┌───────────────┬───────────────┬───────────────┐
│ Original      │ Reference     │ Original      │
│ media         │ 3D            │ AnyCalib 3D   │
├───────────────┼───────────────┼───────────────┤
│ Fine-tuned    │ GeoCalib      │ HandCalib     │
│ 3D            │ 3D            │ 3D            │
└───────────────┴───────────────┴───────────────┘
```

요구 사항:

- 원본 미디어는 항상 패널 하나를 차지한다;
- 선택한 결과마다 3D 패널이 하나씩 있다;
- 현재 프레임은 동기화된 상태를 유지한다;
- 카메라 뷰는 기본적으로 동기화된 상태를 유지한다;
- 결과를 더 추가하더라도 새로운 하드코딩 UI 분기가 필요하지 않아야 한다.

---

# 12. 별도 창 / Detach

기본 시연 화면은 여러 패널이 있는 하나의 큰 Comparison Viewer이다.

또한 다음을 제공한다.

```text
Separate Windows
```

또는:

```text
Detach
```

개별 결과/원본 뷰를 별도 창으로 여는 기능이다.

초기 요구 사항:

- Detach는 추론을 다시 실행하지 않는다;
- 프레임/재생은 가능한 범위에서 동기화된 상태를 유지한다;
- 분리된 3D 카메라는 동기화된 상태를 유지할 수 있다;
- 다시 합치는 기능은 나중으로 미룰 수 있다.

---

# 13. 실행 중 Reference 선택

Viewer는 Reference 선택기를 제공해야 한다.

예시:

```text
Reference [Checkerboard Reference 1500 px ▼]
```

동작:

- 선택한 결과 중 Checkerboard Reference를 사용하는 결과가 정확히 하나라면 기본으로 그것을 선택한다;
- Checkerboard Reference 결과가 여러 개이면 결정적(deterministic) 규칙으로 선택하고 사용자가 바꿀 수 있게 한다;
- 하나도 없으면 적절한 결과를 선택하고, 체커보드 reference가 없다는 점을 명확히 표시한다;
- 사용자는 Viewer가 열려 있는 동안 Reference를 바꿀 수 있다;
- Reference를 바꾸면 이미 불러온 배열만으로 지표를 다시 계산/재선택한다;
- 모델 추론을 다시 실행하지 않는다;
- 기존 Viewer 동작상 이미 필요한 경우가 아니라면 원본 미디어를 다시 불러오지 않는다.

Reference 결과 자체에는 오해를 부르는 0이 아닌 비교 값 대신 `REFERENCE`를 표시해야 한다.

---

# 14. 지표 분류

지표는 과학적 의미에 따라 묶는다.

주요 분류:

```text
Reference Accuracy
Pose / Mesh Shape
Temporal Stability
```

---

# 15. Reference Accuracy 지표 — 주요

이 지표들은 후보 카메라 공간 결과를 선택한 Reference와 직접 비교한다.

HandCalib 카메라 보정 실험에서 가장 중요한 지표이다.

## 15.1 관절별 3D 오차 (Per-Joint 3D Error)

대응하는 관절 `j`에 대해:

```text
e_j = || P_candidate[j] - P_reference[j] ||_2
```

canonical 절대 카메라 공간 좌표를 사용한다.

저장된 좌표의 단위는 미터이다.

다음 단위로 표시한다.

```text
mm
```

따라서:

```text
display_mm = error_m * 1000
```

유효하게 정렬된 검출에 대해서만 계산한다.

관절 대응은 기존 canonical 21관절 순서를 따른다.

## 15.2 손목 위치 오차 (Wrist Position Error)

관절 0이 canonical 손목이다.

```text
Wrist Error =
|| wrist_candidate - wrist_reference ||_2
```

mm로 표시한다.

## 15.3 보정 없는 카메라 공간 MPJPE (Raw Camera-Space MPJPE)

유효하게 대응하는 관절에 대해:

```text
MPJPE =
mean_j || P_candidate[j] - P_reference[j] ||_2
```

Procrustes 정렬을 하지 않는다.

translation 제거를 하지 않는다.

scale 정규화를 하지 않는다.

mm로 표시한다.

UI 표시 이름 제안:

```text
Camera-space MPJPE
```

## 15.4 관절 오차 중앙값 (Median Joint Error)

유효한 관절별 유클리드 오차의 중앙값.

mm로 표시한다.

## 15.5 관절 오차 최댓값 (Max Joint Error)

유효한 관절별 유클리드 오차의 최댓값.

mm로 표시한다.

## 15.6 관절 오차 RMSE (Joint Error RMSE)

```text
sqrt(mean(e_j^2))
```

mm로 표시한다.

---

# 16. 깊이 지표

## 16.1 손목 깊이 오차 (Wrist Depth Error)

부호 있는 값:

```text
candidate_wrist_Z - reference_wrist_Z
```

절댓값:

```text
abs(candidate_wrist_Z - reference_wrist_Z)
```

주 표시는 mm 단위의 절댓값 크기를 사용해야 한다.

## 16.2 관절 깊이 오차 평균 (Mean Joint Depth Error)

```text
mean_j |Z_candidate[j] - Z_reference[j]|
```

mm로 표시한다.

## 16.3 부호 있는 평균 깊이 편향 (Signed Mean Depth Bias)

```text
mean_j (Z_candidate[j] - Z_reference[j])
```

mm로 표시한다.

---

# 17. 카메라 Translation 지표

두 결과 모두 호환되는 카메라 translation을 포함하는 경우:

## 17.1 Translation 벡터 오차

```text
|| t_candidate - t_reference ||_2
```

mm로 표시한다.

## 17.2 Translation Z 오차

```text
|tz_candidate - tz_reference|
```

mm로 표시한다.

## 17.3 Translation XY 오차

```text
sqrt((tx_c - tx_r)^2 + (ty_c - ty_r)^2)
```

mm로 표시한다.

사용할 수 없으면 `N/A`를 표시한다.

관절로부터 translation을 만들어 내지 않는다.

---

# 18. 상대 / 백분율 지표

백분율 지표는 보조적이며 명시적인 분모가 필요하다.

## 18.1 상대 손목 오차 (Relative Wrist Error)

```text
Relative Wrist Error (%) =
Wrist Position Error
/
Reference camera-to-wrist distance
* 100
```

여기서:

```text
Reference camera-to-wrist distance = || wrist_reference ||
```

UI/도움말 텍스트에 이 분모를 드러내야 한다.

유효하지 않으면 N/A를 반환한다.

---

# 19. 원본 Mesh 오차

두 결과 모두 호환되는 MANO 정점을 포함하는 경우:

## 19.1 카메라 공간 MPVPE

```text
MPVPE =
mean_v || V_candidate[v] - V_reference[v] ||_2
```

Procrustes 정렬을 하지 않는다.

mm로 표시한다.

정점 수/topology가 호환될 때만 계산한다.

---

# 20. Procrustes 정렬 지표 — 보조

이 지표들은 국소적인 자세/형상 일치를 볼 때 유용하지만 주요 보정 지표는 아니다.

## 20.1 PA-MPJPE

후보 관절을 Reference 관절에 맞추는 명확히 정의된 similarity Procrustes 정렬을 적용한 뒤 평균 관절 오차를 계산한다.

mm로 표시한다.

## 20.2 PA-MPVPE

호환되는 MANO 정점에 같은 개념을 적용한다.

mm로 표시한다.

## 20.3 해석

PA-MPJPE만으로 카메라 보정이 개선되었다고 주장하지 않는다.

다음과 같은 결과가 나올 수 있다.

```text
low PA-MPJPE
high Camera-space MPJPE
```

이는 국소적인 관절 움직임은 비슷하지만 전역 위치는 잘못되었음을 나타낼 수 있다.

---

# 21. F@5 / F@15

WiLoR 벤치마크 용어에는 다음이 포함된다.

```text
F@5
F@15
```

이름이 존재한다는 이유만으로 구현을 임의로 만들어 내지 않는다.

구현 전에, 사용 가능한 Reference 표현에 맞는 정확한 벤치마크 프로토콜을 확인/재현한다.

프로토콜이 명시적으로 정의되고 테스트된 경우에만 노출한다.

그 전까지는:

```text
PROTOCOL_PENDING
```

---

# 22. AUC-J / AUC-V

WiLoR은 다음을 보고한다.

```text
AUC_J
AUC_V
```

이는 벤치마크별 프로토콜 아래에서 보고된 값이다.

구현 규칙:

- 정확한 평가 곡선/범위/프로토콜을 확인한다;
- 현재 데이터로 재현 가능한 경우에만 구현한다;
- 결정적(deterministic) 테스트로 검증한다;
- 그렇지 않으면 사용할 수 없는 상태로 둔다.

일반적인 AUC 정의를 임의로 만들어 내지 않는다.

---

# 23. Temporal Stability 지표

이 지표들은 다음 질문에 답한다.

> 이 복원 시퀀스는 시간에 따라 얼마나 안정적인가?

Reference Accuracy와는 별개이다.

## 23.1 MPFJE

WiLoR은 연속 프레임 사이의 평균 프레임당 유클리드 관절 변위로 설명한다.

개념적으로:

```text
MPFJE =
mean over valid consecutive frames and joints
|| J[t] - J[t-1] ||_2
```

단위/스케일링은 명시적으로 문서화해야 한다.

## 23.2 MPFVE

연속 프레임 정점 변위에 대한 유사한 지표:

```text
MPFVE =
mean over valid consecutive frames and vertices
|| V[t] - V[t-1] ||_2
```

호환되는 정점이 있을 때만 해당한다.

## 23.3 Jitter

WiLoR은 관절 움직임의 jerk를 사용한다.

수치를 노출하기 전에 정확한 미분/이산화 방식과 단위를 확인해야 한다.

확인 전까지는:

```text
PROTOCOL_PENDING
```

## 23.4 RTE

WiLoR은 RTE를 프레임 간 손목 변위와 관련된 전역 Root Translation Error로 설명한다.

정확한 프로토콜/정규화를 확인해야 한다.

정적인 Wrist Position Error와 혼동하지 않는다.

확인 전까지는:

```text
PROTOCOL_PENDING
```

---

# 24. 지표 구현 상태

지표는 명시적인 상태를 사용한다.

```text
READY
PROTOCOL_PENDING
UNAVAILABLE_FOR_DATA
```

UI는 불러온 데이터/프로토콜에 유효한 지표만 허용한다.

지원하지 않는 지표에 대해 가짜 0 값을 반환하지 않는다.

---

# 25. 프레임 정렬과 손 매칭

Reference와 후보의 비교는 다음을 정렬해야 한다.

- 원본 프레임;
- 손의 좌우/식별;
- canonical 관절 인덱스.

요구 사항:

- 프레임 인덱스/타임스탬프를 따른다;
- `detected`를 따른다;
- NaN은 0이 아니다;
- 왼손은 왼손과 비교한다;
- 오른손은 오른손과 비교한다;
- 유효하지 않은 쌍은 건너뛴다;
- 필요한 경우 유효 샘플 수를 노출한다.

---

# 26. 프레임별 요약과 시퀀스 요약

## 26.1 현재 프레임 지표

실시간 재생에 적합한 지표:

```text
Wrist Error
Camera-space MPJPE
Median Joint Error
Max Joint Error
Depth Error
Translation Error
Per-Joint Error
```

## 26.2 시퀀스 요약

선택 사항:

```text
Mean over frames
Median over frames
RMSE over frames
95th percentile
Valid frame count
```

요약의 범위를 항상 명확히 표시한다.

---

# 27. Per-Joint Error UI

canonical 21개 관절 오차를 모두 지원한다.

선택적 패널:

```text
Joint                     Error
Wrist                     24.3 mm
Thumb 1                   ...
...
Pinky Tip                 ...
```

기존 canonical 관절 순서/이름을 사용한다.

시연의 명료함을 위해 필요하면 기본적으로 숨긴다.

---

# 28. 관절 오차 시각화

선택적 토글:

```text
Show Error Vectors
```

Reference 관절에서 후보 관절까지 잔차(residual) 선을 그린다.

요구 사항:

- 표시 전용이다;
- 원본 데이터를 변경하지 않는다;
- 유효하게 짝지어진 관절만 사용한다;
- 결과가 많을 때 화면이 어지러워지지 않게 한다.

기본적인 지표 텍스트/표 지원 이후에 구현해도 된다.

---

# 29. 실행 중 지표 선택기

Viewer가 열려 있는 동안 지표를 선택할 수 있어야 한다.

권장:

```text
Metrics ▾
```

분류별로 묶인 체크 가능한 항목을 제공한다.

개념상 메뉴:

```text
Reference Accuracy
☑ Wrist Error
☑ Camera-space MPJPE
☑ Wrist Depth Error
☐ Median Joint Error
☐ Max Joint Error
☐ Per-Joint Error
☐ Mean Joint Depth Error
☐ Camera Translation Error
☐ Relative Wrist Error

Pose / Mesh
☐ Camera-space MPVPE
☐ PA-MPJPE
☐ PA-MPVPE
☐ F@5
☐ F@15
☐ AUC-J
☐ AUC-V

Temporal Stability
☐ MPFJE
☐ MPFVE
☐ Jitter
☐ RTE
```

프로토콜 보류 지표는 이유를 설명하고 비활성화하거나 생략한다.

---

# 30. 기본 표시 지표

모든 지표를 기본으로 켜지 않는다.

권장 기본값:

```text
Wrist Error
Camera-space MPJPE
Wrist Depth Error
```

사용 가능한 경우 선택적인 네 번째 기본값:

```text
Translation Z Error
```

---

# 31. 지표 표시

Reference가 아닌 모든 결과에는 연결된 수치 표시가 있어야 한다.

예시:

```text
Original AnyCalib
Wrist Error          24.3 mm
Camera-space MPJPE   18.7 mm
Wrist Depth Error    19.1 mm
```

Reference 결과:

```text
Checkerboard Reference 1500 px
REFERENCE
```

---

# 32. 실행 중 갱신

프레임이 바뀔 때:

- 현재 프레임 지표가 즉시 갱신된다;
- 추론하지 않는다;
- bundle을 다시 열지 않는다.

선택한 지표가 바뀔 때:

- 표시가 즉시 갱신된다;
- 추론하지 않는다.

Reference가 바뀔 때:

- 불러온 배열로부터 다시 계산한다;
- 추론하지 않는다.

---

# 33. 지표 캐싱

비용이 큰 시퀀스 지표는 캐시할 수 있다.

캐시 키에는 다음이 포함되어야 한다.

```text
reference result ID
candidate result ID
metric ID
protocol/version
```

표시/레이아웃/색상 변경이 과학적 캐시를 무효화해서는 안 된다.

---

# 34. 결과 표시 여부 컨트롤

각 결과는 다음을 사용한다.

```text
[standard checkbox] [color swatch] [result name]
```

예시:

```text
☑ ■ Checkerboard Reference
☑ ■ Original AnyCalib
```

현재의 체크박스 indicator 버그를 수정한다.

체크 상태가 가려지도록 체크박스 indicator 자체에 색 스타일을 입히지 않는다.

---

# 35. 색상 의미 체계

확정된 매핑:

```text
Result identity      = base hue
Handedness           = deterministic variants of base hue
Detection Confidence = optional whole-hand color mapping or opacity input
```

왼손/오른손 변형은 구분되면서도 서로 관련되어 보여야 한다.

기존 결과 필드 `confidence`는 shape이 `[frame, hand]`(`left`, 그다음 `right`)인 YOLO 손 bounding-box 검출기 점수를 저장한다. 이는 WiLoR 복원 모델이 내놓는 값이 아니다. 사용자에게 보이는 텍스트에서는 이를 **Hand Detection Confidence**라고 부르며, 간략한 컨트롤에서는 **Detection confidence**라고 쓸 수 있다.

로컬의 Original WiLoR `.cfh` 샘플 세 개를 읽기 전용으로 점검한 결과, shape은 `(570, 2)`, dtype은 `float32`였고 유한한 값은 대략 `0.3284`–`0.8926` 범위였다. 점검한 calibration 변형들 사이에서 confidence 배열은 동일했다. 이는 해당 파일들에 대한 관찰일 뿐이며, 보편적인 스키마 제약이나 모든 모델 실행에 대한 주장이 아니다. 로컬 WiLoR 소스 트리는 별도의 upstream 리비전을 고정(pin)하지 않는다.

이 점수는 WiLoR 복원 신뢰도, 3D 자세가 맞을 확률, 관절이 맞을 확률, 관절 신뢰도, 불확실성 추정치가 아니다. 검출기 점수가 높다고 해서 정확한 3D 복원이 보장되지는 않는다. 손 단위 점수를 21개 관절에 복사하거나 관절별 값을 만들어 내지 않는다.

Detection confidence는 손마다 하나의 값/막대로 표시하거나, 손 전체의 투명도 입력으로 사용하거나, 손 전체의 색상으로 매핑할 수 있다. 이러한 컨트롤은 표시 전용이며 결과 배열이나 지표 계산을 바꿔서는 안 된다. confidence 기반 색상은 결과 식별 색상과 시각적으로 구분되어야 하며, 무지개(rainbow) 스케일보다 지각적으로 순서가 보이는 순차(sequential) 스케일을 권장한다.

---

# 36. 사용자 선택 색상

각 결과에는 클릭할 수 있는 기본 색상 견본(swatch)이 있다.

색상 변경은 표시 전용이다.

다음을 수정해서는 안 된다.

- `.cfh`;
- 좌표;
- detection confidence;
- 지표 값.

세션 간 유지(persistence)는 초기에는 선택 사항이다.

---

# 37. Mesh 투명도

간략한 UI:

```text
Mesh opacity [────●────]
```

Mesh 투명도는 mesh 렌더링만 제어한다. **Use Detection Confidence as opacity**는 별도의 선택적인 손 전체 시각화이다. 두 값을 혼동해서는 안 된다. Mesh가 꺼져 있을 때는 활성 효과가 있는 것처럼 보이지 않도록 mesh 투명도 컨트롤을 비활성화한다.

---

# 38. 기존 Viewer 컨트롤

다음을 유지한다.

- 관절 (Joint)
- 뼈대 (Bone)
- 메시 (Mesh)
- 메시 투명도 (mesh opacity)
- 검출 신뢰도를 투명도로 사용 (Use Detection Confidence as opacity)
- 왼손 (Left Hand)
- 오른손 (Right Hand)
- 격자 (Grid)
- 축 (Axis)
- 정면 (Front)
- 왼쪽 (Left)
- 오른쪽 (Right)
- 위 (Top)
- 손에 맞춤 (Fit Hands)
- 뷰 초기화 (Reset View)
- 이전 (Previous)
- 재생 / 일시정지 (Play / Pause)
- 다음 (Next)
- 프레임 슬라이더
- 지표 CSV
- 지표 JSON

Comparison 재생은 단조(monotonic) 벽시계와 함께 `CanonicalResult.timestamps`를 사용하고, 렌더링이 뒤처지면 오래된 프레임을 건너뛰며, 현재 viewer와 같이 끝에서 처음으로 되돌아간다(wrap). 유효하지 않거나 증가하지 않는 타임스탬프는, 가능하면 양수 타임스탬프 간격의 중앙값을 사용하고, 그다음 기록된 원본 FPS, 그다음 30 fps를 사용한다. 0.1×, 0.25×, 0.5×, 0.75×, 1.0×, 1.25×, 1.5×, 2.0×의 간략한 재생 속도를 제공하며, 속도를 바꿔도 현재 원본 위치는 유지된다. 일시정지하면 표시된 프레임을 그대로 유지한다.

---

# 39. 지표 내보내기

CSV/JSON 지표 내보내기를 확장하여 각 레코드가 다음을 명확히 식별하도록 한다.

- 원본 식별 정보;
- Reference 결과;
- 후보 결과;
- 지표 ID/이름;
- 프로토콜/버전;
- 프레임 인덱스;
- 손의 좌우;
- 해당하는 경우 관절 인덱스/이름;
- 값;
- 단위;
- 유효 상태.

의미가 모호한 라벨 없는 숫자를 내보내지 않는다.

---

# 40. Milestone C-2A — Metric Engine

C-2A는 대규모 대시보드 UI 변경보다 먼저 진행한다.

목표:

> 지표 계산을 과학적으로 올바르고 독립적으로 테스트 가능하게 만든다.

## 40.1 필수 초기 지표

구현/테스트 대상:

```text
Per-Joint 3D Error
Wrist Position Error
Camera-space MPJPE
Median Joint Error
Max Joint Error
Joint Error RMSE
Wrist Depth Error
Mean Joint Depth Error
Signed Mean Depth Bias
Camera Translation Vector Error
Translation Z Error
Relative Wrist Error
```

데이터가 허용하는 경우:

```text
Camera-space MPVPE
PA-MPJPE
PA-MPVPE
```

## 40.2 보조 지표

정확한 프로토콜을 확인한 뒤에만 구현한다.

```text
F@5
F@15
AUC-J
AUC-V
MPFJE
MPFVE
Jitter
RTE
```

프로토콜을 추측하지 않는다.

## 40.3 지표 레지스트리

다음을 담은 가벼운 descriptor/registry를 권장한다.

```text
id
display name
category
unit
frame/sequence scope
data requirements
reference requirement
protocol version
implementation status
```

범용 플러그인 프레임워크는 만들지 않는다.

---

# 41. C-2A 테스트

명백한 해석적 정답이 있는 합성 데이터를 사용한다.

## 완전 일치

모든 Reference 오차 = 0.

## +10 mm X translation (알려진 값)

기대 결과:

```text
all joint errors = 10 mm
Wrist = 10 mm
MPJPE = 10 mm
Depth = 0
```

## +25 mm Z translation (알려진 값)

기대 결과:

```text
MPJPE = 25 mm
Wrist Depth Error = 25 mm
Mean Joint Depth Error = 25 mm
```

## 단일 관절 이상치

검증 대상:

```text
mean
median
max
RMSE
```

## 누락/NaN

유효하지 않은 샘플은 건너뛰며, 0으로 대체하지 않는다.

## 왼손/오른손

손 사이의 교차 매칭은 없다.

## PA 테스트

후보가 알려진 similarity 변환만큼만 다르다.

기대 결과:

```text
Camera-space MPJPE > 0
PA-MPJPE ≈ 0
```

---

# 42. Milestone C-2B — Comparison Dashboard

C-2A 통과 이후:

- N개 결과 불러오기;
- 실행 중 Reference 선택기;
- 실행 중 지표 다중 선택;
- 현재 프레임 지표;
- 선택적 시퀀스 요약;
- 관절별 표;
- Overlay;
- 적응형 Split;
- 항상 보이는 원본 미디어;
- 체크박스 시각 수정;
- 색상 견본;
- 손 좌우 변형;
- 선택적인 Hand Detection Confidence 값/막대/손 전체 색상/투명도;
- Detection Confidence 시각화와 분리된 간략한 Mesh 투명도;
- 별도 창 / Detach.

---

# 43. 시연 우선 레이아웃

우선순위:

1. 원본 비디오;
2. 결과 식별 정보;
3. 선택한 Reference;
4. 3D 비교;
5. 선택한 2–4개의 지표;
6. 선택적인 고급 도구.

지원하는 모든 지표를 기본으로 표시하지 않는다.

---

# 44. Viewer 동작에서는 추론 없음

다음 동작은 절대로 모델을 다시 실행해서는 안 된다.

```text
Overlay ↔ Split
adaptive grid changes
Reference selection
metric selection
color selection
Left/Right toggles
Joint/Bone/Mesh
Grid/Axis
Opacity
Detach
frame navigation
```

---

# 45. 과학적 데이터 변경 금지

지표/시각화는 다음을 절대로 다시 쓰지 않는다.

- canonical 배열;
- 원본 관절;
- 정점;
- focal 출처(provenance);
- 카메라 translation;
- 원본 해시.

---

# 46. Milestone D — Calibration 모델 확장

C-2 이후:

```text
Original AnyCalib
Fine-tuned AnyCalib
Original GeoCalib
HandCalib
Checkerboard Reference
```

실제로 실행이 검증된 백엔드만 활성화할 수 있다.

Fine-tuned AnyCalib은 HandCalib과 별개로 유지한다.

GeoCalib은 통합하기 전에 upstream/라이선스/런타임/API/focal 의미(semantics) 검증이 필요하다.

과학적으로 정의된 실제 런타임 모델이 생기기 전까지 HandCalib은 사용할 수 없는 상태로 둔다.

---

# 47. Milestone E — 성능 / 패키징

이후:

```text
long-video RAM usage
lazy media decoding
viewer frame cache
backend/model VRAM lifecycle
portable Windows build
release packaging
```

우선순위가 다시 정해지지 않는 한 실시간(Realtime)은 계속 보류한다.

---

# 48. 현재 마일스톤 상태

```text
A     COMPLETE
B     COMPLETE
C-1   IMPLEMENTED + MANUALLY APPROVED
C-2A  IMPLEMENTED + AUTOMATED TESTS PASS
C-2B  PRESENTATION AND MEDIA HARDENING IMPLEMENTED; FINAL VALIDATION IN PROGRESS
D     LATER
E     LATER
```

C-1 변경 사항이 아직 커밋되지 않았다면, C-2를 시작하기 전에 일반적인 commit/push를 마무리한다.

---

# 49. 승인 기준 — C-2A

C-2A는 다음을 모두 만족할 때만 완료로 본다.

- Reference/후보 정렬이 명시적이다;
- 21관절 대응이 보존된다;
- Per-Joint Error가 구현되어 있다;
- Wrist Error가 구현되어 있다;
- Camera-space MPJPE가 구현되어 있다;
- Median/Max/RMSE가 구현되어 있다;
- 깊이 지표가 구현되어 있다;
- 데이터가 있을 때 translation 지표가 구현되어 있다;
- Relative Wrist 분모가 문서화되어 있다;
- MPVPE가 호환되는 topology 조건으로 보호된다;
- PA-MPJPE가 테스트되어 있다;
- PA-MPVPE가 적절히 보호된다;
- 지원하지 않는 벤치마크 프로토콜을 만들어 내지 않는다;
- 누락/NaN 동작이 테스트되어 있다;
- 왼손/오른손 매칭이 테스트되어 있다;
- 단위가 명시적이다;
- 합성 해석적 테스트가 통과한다;
- 원본 배열이 변경되지 않는다.

---

# 50. 승인 기준 — C-2B

C-2B는 다음을 모두 만족할 때만 완료로 본다.

- 원본과 N개 결과를 지원한다;
- Overlay가 동작한다;
- Split이 항상 원본 미디어를 유지한다;
- Split이 적응형 N패널 레이아웃을 사용한다;
- 실행 중 Reference 선택기가 동작한다;
- 모호하지 않을 때 Checkerboard Reference가 자동 선택된다;
- 지표 다중 선택이 실시간으로 동작한다;
- 간결한 기본 지표 집합이 있다;
- 재생 중 현재 프레임 값이 갱신된다;
- Reference 변경에 추론이 필요하지 않다;
- Per-Joint 표를 사용할 수 있다;
- 표시 체크박스가 시각적으로 올바르다;
- 별도의 색상 견본이 있다;
- 기본 hue를 선택할 수 있다;
- 왼손/오른손 변형을 구분할 수 있다;
- Hand Detection Confidence는 YOLO box 검출기 점수이며 `[frame, hand]`로 저장된다;
- Detection Confidence는 손 전체 표시에만 영향을 줄 수 있으며, 관절별 confidence나 지표 가중치에는 절대 사용하지 않는다;
- Detection Confidence 시각화와 분리된 간략한 Mesh 투명도가 있다;
- 별도 창 / Detach가 동작한다;
- Viewer 전용 동작은 추론을 다시 실행하지 않는다;
- 지표 내보내기가 동작한다;
- 원본이 없는 결과도 볼 수 있다.

---

# 51. 확정된 결정 사항

1. 체커보드는 `Reference`이며, 자동으로 true GT가 되지 않는다.
2. 원본 하나 + Calibration 하나 + Reconstruction 하나 = `.cfh` 하나.
3. 같은 원본 여부는 SHA256으로 판단한다.
4. 내부 중간 파일은 계속 숨긴다.
5. 자동 미리보기 비디오는 없다.
6. 기존 focal 전파는 변경하지 않는다.
7. 기존 원본 좌표 규약은 변경하지 않는다.
8. 과학적으로 타당한 경우 같은 Reconstruction 백엔드를 재사용한다.
9. 비교는 N개 결과를 지원한다.
10. Split은 항상 Original media를 보여 준다.
11. 기본 Split은 적응형 다중 패널 창 하나이다.
12. 별도 창은 부차적이다.
13. Reference는 실행 중에 바꿀 수 있다.
14. 지표는 실행 중에 바꿀 수 있다.
15. 지표 변경은 추론을 다시 실행하지 않는다.
16. 주요 보정 지표는 보정 없는 카메라 공간 Reference 오차이다.
17. PA 지표는 보조적이다.
18. 21관절 오차를 지원한다.
19. Wrist Error는 주요 시연 지표이다.
20. 백분율 오차에는 명시적인 분모가 필요하다.
21. 정의되지 않은 벤치마크 프로토콜은 절대 만들어 내지 않는다.
22. 구성(configuration) 식별 = base hue.
23. 손 좌우 = hue 변형.
24. 기존 `confidence` 결과 필드는 YOLO Hand Detection Confidence `[frame, hand]`를 뜻하며, 투명도는 그 점수의 선택적인 시각화 방식 중 하나일 뿐이다.
25. Viewer 색상은 결과 파일을 변경하지 않는다.
26. C-2A의 정확성이 C-2B 대시보드 확장보다 우선한다.
27. 새로운 Calibration 모델은 D에 속한다.


---

# 52. 변경 관리

모든 구현 에이전트는 다음을 지켜야 한다.

1. 먼저 이 사양을 읽는다;
2. 편집하기 전에 현재 저장소를 점검한다;
3. 기존에 동작하는 기능을 보존한다;
4. 지표 정의를 조용히 바꾸지 않는다;
5. 지표 공식과 단위를 문서화한다;
6. Reference Accuracy, Pose/Mesh, Temporal Stability를 구분한다;
7. 알려지지 않은 지표 프로토콜을 추측하지 않는다;
8. 구현한 지표에 대한 해석적 테스트를 추가한다;
9. 결과 개수를 하드코딩하지 않는다;
10. Viewer 전용 상호작용에서 추론을 하지 않는다;
11. 현실적으로 가능한 범위에서 하위 호환성을 보존한다;
12. 명시적으로 승인된 확정 결정 변경이 있으면 이 사양을 갱신한다.

## C-2B UI Fix Pass 표시 계약

- Comparison Viewer는 원본과 3D 뷰포트를 우선시하며 상시 지표 표를 표시하지 않는다.
- 선택한 프레임 단위 지표는 결과별로 묶인, 내부적으로 스크롤되는 간략한 오버레이 그리드로 나타난다. 선택한 Reference에는 `REFERENCE`를 표시하고 자기 자신과의 비교 지표는 표시하지 않는다.
- Per-Joint Error는 필요할 때 21관절 Left/Right 상세 표를 연다. Error vector는 독립적인 시각화로 유지한다.
- View, Results, Reference, Metrics, Detection confidence, 색상 컨트롤은 간략하게 유지하며, 결과 색상 견본은 표시 여부 컨트롤과 분리해 둔다.
- Split 모드는 원본 패널을 유지하고, 표시되는 결과 패널을 적응형 그리드로 배치한다. Comparison Viewer의 최소 크기는 1280×720이며, 시각 검토 목표는 1920×1080이다.
- Checkerboard의 Reference Focal 열 헤더가 라벨로 유지되며, 해당 행에는 중복 라벨 없이 값 컨트롤이 들어간다.
- 이번 pass는 표시만 변경한다. 지표 정의, 결과 배열, 추론 동작은 변경되지 않는다.

## C-2B Presentation Redesign 계약

C-2B 대시보드 기반은 체크포인트로 저장되어 있다. 이는 C-2B의 완료가 아니다. 다음 구현 pass는 표시 재설계이며, 기존 과학적 지표 정의, Reference 동작, 결과 표시 여부, confidence 출처(provenance), 내보내기, 추론 재실행 없음 동작을 보존해야 한다.

### 뷰포트 내 HUD와 주석

- 지표 및 Detection Confidence HUD는 연결된 3D 뷰포트 위에 표시 레이어로 렌더링된다. HUD가 뷰포트 지오메트리를 줄이는 형제 레이아웃 셀, 사이드 패널, 스크롤 영역이 되어서는 안 된다.
- 뷰포트가 계속 지배적인 화면이어야 한다. HUD 내용은 간략하고 읽기 쉬우며 대비가 높아야 하고, 손을 불필요하게 가려서는 안 된다. HUD에는 스크롤 영역이나 스크롤바가 없다. 선택한 크기에서 최소 7 pt까지 글꼴을 줄여 행들을 세로로 맞추되, 뷰포트 지오메트리, 행 수, 선택한 크기가 바뀔 때만 다시 계산한다. 더 많은 행을 맞추기 위해 3D 뷰를 줄여서는 안 된다.
- 후보 HUD는 결과를 식별하고 현재 프레임에 대해 선택한 집계 지표를 보여 준다. Overlay 모드는 값을 결과별로 묶는다. Reference는 자기 자신과의 비교 지표 행 없이 식별 정보와 `REFERENCE` 배지를 보여 준다.
- Detection Confidence는 검출된 손마다 최대 한 번 표시하며, 검출기 confidence임을 명시한다. 없는 값은 사용할 수 없는 상태로 두며 만들어 내지 않는다.
- 관절 주석은 `Off`, `Error (mm)`, `Joint name` 모드를 가진 별도의 선택적 표시 레이어이다. 호환되는 모드는 함께 사용할 수 있다. `Error (mm)`는 후보와 선택한 Reference 사이의 기존 관절별 유클리드 거리이며 confidence가 아니다. 원본 좌표를 바꾸지 않고 현재 투영된 관절 위치 근처에 라벨을 그린다. 유효하게 짝지어진 관절만 표시하고, 선택한 Reference 맥락을 식별할 수 있게 한다.
- 기존 21행 Per-Joint Details 뷰는 정확한 검사를 위해 계속 제공하며, 뷰포트 내 주석과는 구분된다.
- HUD 크기, 배경 불투명도, 모서리/위치는 사용자가 조정할 수 있다. 기본값은 가독성과 손의 가시성을 보존해야 하며, 테마와 무관하게 특정 텍스트 색상을 확정하지 않는다.

### Presentation Mode와 컨트롤

- 전체 화면 옵션이 있는 Presentation Mode를 제공한다. 미디어가 재생되는 동안 사용자 입력 없이 약 2초가 지나면 툴바/컨트롤 크롬을 자동으로 숨기고, 미디어, 3D 뷰포트, HUD, 주석은 계속 표시한다.
- 마우스 이동, 클릭, 키보드 입력이 있으면 컨트롤이 다시 나타난다. 일시정지하면 컨트롤이 계속 표시된다. 열려 있는 메뉴/대화상자, 진행 중인 슬라이더 드래그, 진행 중인 패널 순서 변경은 상호작용이 끝날 때까지 자동 숨김을 막는다.
- 기존의 간략하고 내용 크기에 맞춘 컨트롤을 유지한다. 사용하지 않는 너비를 채우려고 버튼을 늘리지 않는다.
- 컨트롤 의미: View와 Reference는 단일 선택, Results와 Metrics는 다중 선택이며, 지오메트리 표시 여부와 Detection Confidence 표시 옵션은 독립적인 토글이다.
- confidence 메뉴 이름은 **Detection confidence**로 하고 `Use as opacity`, `Show value`, `Show bar` 옵션을 둔다. 색상 선택기 이름은 **Color by**로 하고 `Result`와 `Detection confidence` 선택지를 둔다.
- `Mesh opacity`는 confidence-투명도 토글과 분리하여 유지하고, Mesh가 꺼져 있는 동안 비활성화한다.
- Error Vectors는 대상 후보를 명시한 명확한 켜기/끄기 동작으로 만든다. Detach는 보조 `More` 메뉴에 두어 주요 보기 컨트롤을 밀어내지 않게 한다.
- 과거 Split 계약(Phase D.1에서 대체됨): Original media는 고정되어 있었고 결과 패널만 순서를 바꿀 수 있었다. Phase D.1에서는 Source Media가 결과 패널과 함께 이동할 수 있다.
- 자동 숨김, 전체 화면, 순서 변경, HUD 컨트롤, 주석, 컨트롤 메뉴 변경은 추론을 다시 실행하거나 canonical 결과를 변경해서는 안 된다.

### Detection Confidence 확정 결정

1. 현재 `confidence` 필드는 `det.boxes.conf`에서 가져와 `HandPrediction.score`로 전달되는 YOLO 손 bounding-box 검출기 confidence이다.
2. 현재 저장되는 shape은 left/right 손 슬롯을 가진 `[frame, hand]`이며, `[frame, hand, joint]`가 아니다.
3. 이는 WiLoR 복원 confidence, 3D 정확도 확률, 관절별 confidence, 불확실성이 아니다.
4. 손 점수를 관절에 복제하거나 관절별 점수를 만들어 내지 않는다.
5. 손 전체의 숫자/막대/투명도/색상 시각화는 Detection Confidence라고 표시한 경우에 허용된다. 이를 지표/결과의 가중치나 보정에 사용하지 않는다.
6. 향후 실제 관절 confidence를 도입하려면, 관절별 값을 실제로 내놓는 백엔드와 별도로 명세된 canonical 필드 및 출처(provenance)가 필요하다. 이는 현재 C-2B 범위 밖이다.
7. Per-Joint Error 주석은 밀리미터 단위의 오차이며 confidence와 분리되어 있다.

### C-2B 상태

Presentation Redesign과 미디어 메모리 최적화가 구현되었다. 이 상태는 2026-11-03에 사용자가 최종 Windows 검토를 마치고 C-2B를 수동 승인하면서 대체되었다. 아래의 최종 종료(closure) 기록을 참고한다.

## C-2B 미디어 소스 로딩 상태

Comparison 및 저장된 결과 viewer는 소스를 키로 하는 비동기 프레임 provider를 공유한다. 비디오 RGB 프레임은 요청될 때만 디코딩되며 384 MiB 바이트 한도의 LRU 캐시에 유지된다. 이미지는 정적 캐시 프레임 하나를 사용한다. 표시용 이미지는 캐시된 NumPy 프레임에서 복사하므로 캐시 축출(eviction)이 보이는 QImage를 무효화할 수 없다. 원본이 없거나 변경되어도 저장된 3D 결과를 보는 데는 지장이 없다. 같은 원본의 결과 세 개를 가진 Windows 570프레임 `4_assemble.mp4` 원본에서 측정한 캐시는 379.7 MiB로 유지되었고, 프레임 569까지 디코딩한 뒤 프로세스 RSS는 594.5 MiB, 재생 후에는 606.9 MiB였다. 이는 이전에 관찰된 약 3.7 GiB의 전체 프레임 사전 로드와 비교된다. 이는 로컬 벤치마크일 뿐이며 플랫폼 전반의 메모리 보장이 아니다.

C-2B Final Validation은 2026-11-03에 사용자가 수동으로 승인했다. 과거 항목은 어떤 자동화 및 로컬 시각 검사가 개별적으로 기록되었는지를 보존한다.


## C-2B Final Stabilization and Hardening

- 컨트롤 크롬이 숨겨지고 다시 나타나는 동안 원본 뷰포트와 3D 뷰포트의 지오메트리를 고정한다. 컨트롤은 간략한 바깥 여백을 사용하며 일반적인 1280x800 검토 목표 안에 들어간다.
- Pin은 명시적으로 체크된 모양과 `Pinned` 라벨을 가지며, 고정된 컨트롤은 자동으로 숨겨지지 않는다. 마우스를 움직이면 클릭 없이도 숨겨진 컨트롤이 복원된다.
- QToolButton 메뉴와 보이는 QComboBox 선택기는 동일한 일시적 hover 및 클릭 래치(click-latched) 정책을 사용한다. hover하면 즉시 열리며, 컨트롤과 팝업 모두를 벗어나면 일시적 팝업이 닫힌다. 클릭하면 바깥 클릭, Escape, 두 번째 토글, 동작 선택, 또는 일반적인 닫힘이 있을 때까지 팝업이 고정(latch)된다. 고정된 팝업은 다른 hover 대상보다 우선하며, 다른 드롭다운을 클릭하면 이전 팝업을 닫고 새 팝업을 연다.
- 기본 HUD는 스크롤 영역, 스크롤바, 패널 테두리, 배경, 결과 그룹 구분선이 없는 투명 텍스트이다. 선택적인 은은한 배경은 명시적인 설정으로 남는다. 글꼴 맞춤은 뷰포트 지오메트리, 행 수, 선택한 크기 변경에만 한정되며, 재생 중 갱신은 라벨 위젯을 재사용한다.
- Comparison 재생은 `requested_frame`과 `presented_frame`을 분리한다. 요청한 원본 프레임이 없는 동안에는 원본 이미지, 2D/3D 결과, mesh, error vector, 주석, 지표/HUD, 슬라이더, 상태가 이전에 표시된 프레임을 유지한다. ready 알림은 여전히 가장 최근 요청과 일치할 때만 적용된다. 재생 시간은 계속 흐르며 프레임을 건너뛸 수 있다. 일시정지하면 대기 중인 재생 표시가 무효화되고, 수동 탐색(seek)은 준비되는 즉시 정확히 요청한 프레임을 표시한다. 원본 이미지는 마지막으로 유효하게 디코딩된 프레임을 유지한다.
- 드롭다운형 컨트롤 점검: Results (QToolButton/QMenu, 다중 선택), Reference (QComboBox, 단일 선택), Metrics (QToolButton/QMenu, 다중 선택), Color by (QComboBox, 단일 선택), Detection (QToolButton/QMenu, 다중 옵션), Error vectors (QToolButton/QMenu), Joints (QToolButton/QMenu), HUD (QToolButton/QMenu), More (QToolButton/QMenu), Speed (QComboBox, 단일 선택).
- Viewer 상호작용은 추론을 다시 실행하거나 canonical 결과를 수정하지 않는다.

C-2B 수동 승인은 2026-11-03에 기록되었다. 이 문서 끝부분의 공식 종료 기록을 참고한다.

## C-2B Final Sync & Menu Consistency Fix

- Comparison 표시는 RGB, 2D/3D, mesh, 지표/HUD, 주석, 슬라이더, 상태에 대해 하나의 `presented_frame`을 사용한다. 비동기 캐시 미스(miss)는 이전의 전체 표시를 유지하며, 오래된 완료 알림은 무시한다.
- 재생 시계 시간은 디코딩 중에도 진행되며 중간 프레임을 버릴 수 있다. 일시정지하면 대기 중인 재생 표시를 버린다. 일시정지 상태의 수동 탐색은 가장 최근의 정확한 목표로 유지되며 원본 프레임이 준비되면 표시된다.
- Results, Metrics, Detection, Vectors, Joints, HUD, More는 QToolButton/QMenu를 사용한다. Reference, Color by, Speed는 QComboBox 선택기로 유지한다. 보이는 모든 드롭다운 컨트롤은 즉시 hover로 열리며 동일한 일시적/클릭 고정 방식의 닫힘 정책을 따른다. 다른 컨트롤을 클릭하면 이전 고정을 해제하고 새 컨트롤을 연다. 단순 hover는 고정된 팝업을 빼앗지 않는다.
- 이번 pass는 canonical 결과 데이터, 지표 정의, 추론, 용량 제한이 있는 미디어 캐시, 단일 결과/비교 viewer 라우팅을 변경하지 않는다.
- 이번 pass의 검증과 일반 Windows GUI 증거는 `VALIDATION_CHECKLIST.md`에 기록되어 있으며, 사용자 승인은 아래에 기록한다.

## C-2B 최종 종료

**C-2B 완료 — 사용자 수동 승인** (2026-11-03). 사용자는 2×에서의 원본/2D/3D 동기화, 일시정지/탐색(seek), 팝업 및 hover 상호작용, HUD, 주석, 재생 속도 매트릭스, QWindow 이벤트 필터 핫픽스 이후의 깨끗한 콘솔을 포함한 최종 Windows 동작을 확인했다. 이 전체 승인은 개별 레이아웃 사례가 `VALIDATION_CHECKLIST.md`에 따로 증거로 기록되어 있지 않은 한 해당 사례가 수동 검사되었음을 의미하지 않는다.

## C-2C Unified Result Viewer

저장된 `.cfh` 결과는 사용자가 결과를 하나 열든 여러 개 열든 최신 Comparison Viewer 엔진을 사용한다. 결과 하나는 Single Result 모드로 들어가고, 둘 이상은 Comparison 모드를 유지하며 원본 미디어 SHA256 식별 정보가 일치해야 한다. 애플리케이션은 처리 후 자동 미리보기에서도 이 경로를 사용한다.

Single Result 모드는 최신 원본/2D/3D 표시, Overlay 및 원본+결과 Split 뷰, 타임스탬프 기반 재생 컨트롤, 용량 제한이 있는 비동기 원본 provider, 검출기 confidence 컨트롤을 유지한다. 구성(configuration) 식별 정보를 보여 주며, Reference 선택, Reference 대비 차이 지표 HUD/메뉴, error vector, 오차 값 관절 라벨, 비교 지표 내보내기, 결과 순서 변경은 생략한다. 자기 자신을 Reference로 하는 지표는 계산하거나 표시하지 않는다. 원본이 없거나 변경되어도 저장된 3D 결과를 보는 데는 지장이 없다. 원본 해시가 없는 단일 bundle도 열 수 있으며, 다중 결과 비교에서는 해시 일치가 여전히 필수이다.

기존 NPZ/세션 호환을 위해 레거시 `ResultViewer` 구현은 계속 사용할 수 있다. 이번 pass는 `.cfh` 애플리케이션 경로를 바꾸며, 과학적 결과 페이로드, 좌표, 지표, confidence 출처(provenance), 추론은 변경하지 않는다.

## First-User UX & Stability Pass

**상태:** 사양 작성만 완료. 구현은 시작되지 않았다.

이는 C-2C 이후의 후속 작업으로, 팀원이 애플리케이션을 처음 사용한 경험을 바탕으로 한다. 실행부터 미디어 선택, 구성, 처리, 결과 열기, 재생, 3D 검사까지의 전 과정을 다룬다. 이 pass는 발견 용이성(discoverability), 레이아웃 위계, 용어, 상호작용 일관성, 재현된 안정성 문제를 다룬다. 과학적 기능이나 추론 기능은 추가하지 않는다.

### 프로젝트 상태와 범위

- C-2B는 계속 **COMPLETE — USER MANUALLY APPROVED**(2026-11-03) 상태이다.
- C-2C Unified Result Viewer는 계속 구현 완료이며 **READY FOR USER REVIEW** 상태이다.
- 이 pass는 두 마일스톤과 별개이다. 사양은 검토 준비가 되었으며, 구현과 검증은 대기 중이다.
- C-2B와 C-2C 기록, 그리고 모든 과학적, bundle, preset, 백엔드 호환 계약을 보존한다.

### P0 안정성 및 기능 요구 사항

#### Windows 기본 미디어 대화상자

보고된 기본(native) 대화상자 실패는 `Windows media dialog unavailable / using the fallback media picker`를 표시한 뒤 `counting selected media failed (HRESULT 0x80004002)`가 이어지는 현상이었다. 메시지를 닫으면 Windows 탐색기 스타일 선택기 대신 Qt 대체(fallback) 선택기가 열렸다. 이를 P0 기능 버그로 취급한다.

정상적으로 지원되는 Windows 환경에서는 Windows Common Item Dialog가 기본 미디어 선택기이다. 파일이나 폴더를 선택할 때 보고된 HRESULT 실패가 발생해서는 안 된다. 대체 선택기는 기본 대화상자를 정말로 사용할 수 없을 때만 사용한다. 대체가 필요하면 그 이유를 읽기 쉬운 말로 설명하고, 애플리케이션을 계속 실행하며, 선택 작업을 이어 갈 수 있게 한다. 정상적인 Windows 시스템에서 대체 선택기를 일상적인 경로로 사용하는 것은 실패이다.

기본 선택기는 단일 파일 선택, 다중 파일 선택, 폴더 선택, 현재 폴더 선택, C: 및 D:의 위치, 취소, 대화상자 닫기 후 다시 열기, 반복 사용을 지원해야 한다.

#### 공유 `MediaFrameProvider`의 소유권과 해제

원본마다 RAM이 누적된다는 보고를 P0 수명 주기 및 메모리 버그로 취급한다. 공유 원본 디코딩과 provider별 용량 제한 캐시는 계속 필요하다.

provider 소유권은 acquire/release 의미 체계 또는 이에 상응하는 소유권 모델을 따라야 한다.

- 같은 원본을 동시에 사용하는 viewer는 그 provider를 공유한다.
- 여러 사용자 중 하나를 닫아도 나머지 사용자를 위해 provider는 계속 사용할 수 있다.
- 마지막 사용자를 닫으면 해당 원본을 레지스트리에서 제거하고, 디코드 워커를 중지하며, 캐시와 기타 원본 리소스를 해제한다.
- 애플리케이션을 종료할 때 아직 등록된 모든 provider를 최종 정리한다.
- 비디오 전체를 미리 로드하지 않는다. 활성 provider마다 프레임 캐시를 기존 384 MiB 한도로 제한한다.

서로 다른 원본 비디오의 결과 A, B, C를 차례로 열고 재생하고 닫은 뒤에는, 닫힌 원본이 provider나 전체 캐시를 유지해서는 안 된다. 승인 기준은 활성 provider 수, 레지스트리 항목, 워커 수, 디코딩된 캐시 바이트에 관한 것이다. Python, Qt, GPU 할당자가 메모리를 계속 보유할 수 있으므로 프로세스 RSS가 처음 값으로 정확히 돌아올 필요는 없다.

#### Error Vectors 후보 상태

설명되지 않는 작은 후보 창과 반복되는 `Off → Candidate → Off → Candidate` 실패를 P0/P1 기능 상호작용 버그로 취급한다. 후보 선택은 Vectors 컨트롤 또는 명확히 연결된 메뉴 안에서 이루어져야 하며, 설명되지 않는 작은 팝업/창을 열어서는 안 된다. Off와 후보를 반복해서 선택해도 동작해야 한다. 모든 전환 후에 선택된 UI 상태와 렌더링된 vector가 일치해야 하며, 후보를 바꿀 때 오래된 vector나 상태가 남아서는 안 된다.

#### HUD 크기, 레이아웃 안정성, 식별 텍스트

HUD 크기는 기능 상태 버그이다. 다음 값을 구분해서 유지한다.

- **요청한 HUD 크기(Requested HUD size):** 사용자가 선택한 Small, Medium, Large.
- **실제 HUD 크기(Effective HUD size):** HUD를 뷰포트에 맞춘 뒤 현재 렌더링되는 글꼴 크기.

뷰포트에 여유가 있으면 실제 크기는 요청한 크기와 일치해야 한다. 공간이 부족하면 HUD는 맞추기 위해 실제 글꼴 크기를 줄일 수 있다. 여유가 다시 생기면 요청한 크기를 복원한다. Small을 한 번 선택했다고 해서 실제 크기가 영구히 제한되거나 이후의 Medium 또는 Large 선택이 막혀서는 안 된다.

HUD 글꼴 맞춤은 실제 뷰포트 경계, 요청한 HUD 크기, 현재 HUD 내용에만 의존해야 한다. Results/Detection 팝업을 열거나 닫거나, 메뉴 포커스를 바꾸거나, 메뉴 체크 상태를 바꿔도, 뷰포트와 HUD 내용이 바뀌지 않았다면 일시적으로 줄어들어서는 안 된다.

Reference 식별 텍스트는 라벨, focal 값, 단위, 배지가 시각적으로 연결되어 있어야 한다. 간략한 형태 `Manual Focal 1500 px [REFERENCE]`를 권장한다. 좁은 뷰포트에서는 의미 단위 그룹으로 자연스럽게 줄바꿈하고, `px`가 숫자와 다른 줄에 홀로 남거나 라벨이 모호해지도록 배지가 식별 정보에서 떨어져 나가서는 안 된다.

### MainWindow 첫 사용자 UX

#### Preset 및 구성 컨트롤

Preset 행에는 preset 선택기, Preset Actions, Set as default를 포함한 preset 관련 컨트롤이 있어야 한다. 이 행에서 Add Configuration을 제거한다. 구성 표 아래에 Name 열과 자연스럽게 정렬되도록 `+ Add` 컨트롤을 둔다. 행을 추가해도 마지막 구성 행 아래에 계속 위치해야 하며, 기존 Add Configuration 행 생성 동작은 그대로 유지한다.

구성 열 순서는 다음과 같다.

```text
Name | Calibration | Focal | Reconstruction | Action
```

Focal은 Calibration의 파라미터이므로 Calibration 바로 다음에 온다.

#### Manual Focal 용어와 필드 상태

focal length를 픽셀 단위로 직접 입력받는 calibration 옵션에는, 사용자에게 보이는 표시 계층 전반에서 **Manual Focal**을 일관되게 사용한다. 이는 Main Window의 선택기와 구성 행, Viewer의 결과/구성 이름, 새로 만들어지는 사용자 대상 구성/결과 표시 이름에 적용된다. 그 파라미터는 **Focal (px)**로 표시한다. 숫자 필드는 Manual Focal에서만 활성화하고, 다른 calibration 방법에서는 비활성화하거나 명확한 대시/N/A 상태로 표시한다. focal 값이 있는 Viewer 이름은 **Manual Focal 1500 px**로 읽혀야 하며, 이름, 값, `[REFERENCE]` 배지는 HUD에서 자연스러운 의미 단위 그룹으로 유지한다(예: **Manual Focal 1500 px [REFERENCE]**).

UI 문구와 내부 식별자는 분리한다. 기존 `calibration_model_id = checkerboard_reference`는 그대로 유지할 수 있다. 기존 preset, `.cfh` 결과, 메타데이터, 과학적 스키마를 보존한다. UI 이름 변경만으로 내부 ID나 스키마 마이그레이션이 일어나서는 안 된다. 과거에 저장된 데이터를 다시 쓰거나 마이그레이션하지 않으며, 기존 파일의 이름을 강제로 바꾸지 않는다. 저장된 표시 이름이 **Checkerboard Reference**인 과거 `.cfh` 메타데이터를 표시할 때, Viewer는 내부 모델 ID나 메타데이터 맥락을 이용해 표시를 **Manual Focal**로 정규화할 수 있으나, 파일이나 그 메타데이터를 수정해서는 안 된다.

#### 설정 위계와 Output 행

현재 Theme/Language 영역과 Sampling/Sample Count/Aggregate 영역의 위치를 서로 바꾼다. Sampling과 aggregation은 처리 구성과 시각적으로 가깝게 두고, Theme과 Language는 애플리케이션 환경설정 및 Output과 함께 묶는다. 새로운 테마/설정 프레임워크는 추가하지 않는다.

Output 경로, Browse, Collision 정책은 하나의 간결하고 논리적인 행에 표시한다. 일반적인 경로를 확인할 수 있도록 경로 필드가 가로 늘어남의 대부분을 차지하게 한다. 창 너비가 허용하는 범위에서는 Browse와 Collision을 같은 행에 두고, 더 작은 너비에서는 잘림을 최소화한다.

### Viewer 재생 및 모드 컨트롤

재생 푸터는 좌우 가로 여백이 균형 잡혀 있어야 하며 하단 여백과 일관된 자연스러운 간격을 가져야 한다. 컨트롤이 뷰포트/창 가장자리에 붙어 있어서는 안 된다.

Speed 드롭다운을 `▼ 1.0× ▲`와 같은 스테퍼(또는 이에 상응하는 것)로 바꾼다. 현재 속도를 계속 표시하고, 기존 preset `0.1×, 0.25×, 0.5×, 0.75×, 1.0×, 1.25×, 1.5×, 2.0×`를 사용하며, 아래/위 컨트롤이 인접한 preset을 선택하도록 한다. 한계에 도달하면 해당 컨트롤을 비활성화하거나 아무 동작도 하지 않게 한다. 속도를 바꿔도 현재 원본 시간 위치와 기존 타임스탬프 기반 재생 시계 의미 체계가 유지되어야 한다.

Previous, Play/Pause, Next 텍스트 버튼을 적절한 Qt 기본 미디어 아이콘 또는 `QStyle` 표준 아이콘으로 바꾼다. 재생 컨트롤은 일시정지 중에는 Play를, 재생 중에는 Pause를 표시해야 한다. 툴팁과 접근성 이름을 유지한다. Stop, Fast Forward, Rewind 기능은 추가하지 않는다.

별도의 Overlay 및 Split 버튼을 배타적인 2상태 세그먼트 컨트롤 또는 이에 상응하는 것으로 바꾼다. 항상 정확히 하나의 모드가 활성 상태여야 하며 명확히 표시되어야 한다. 두 모드를 모두 끌 수 있어서는 안 된다.

Pin을 명시적이고 읽기 쉬운 토글로 만든다. OFF는 컨트롤이 자동으로 숨겨질 수 있음을, ON은 컨트롤이 계속 표시됨을 뜻한다. 현재 상태는 스타일시트 색상에만 의존하지 않고 분명히 드러나야 한다.

### HUD 직접 조작

HUD를 드래그하는 것이 위치를 지정하는 주된 방법이다. HUD 위에서 누르면 HUD가 포인터 상호작용을 가져가며, 드래그하는 동안 같은 제스처에 대해 3D 뷰포트가 회전(orbit)하거나 이동(pan)하거나 주석 hover를 바꿔서는 안 된다. 놓으면 HUD는 허용된 네 개의 앵커(왼쪽 위, 오른쪽 위, 왼쪽 아래, 오른쪽 아래) 중 가장 가까운 곳에 스냅한다. 가장 가까운 모서리는 HUD 중심 또는 이에 상응하는 지오메트리로 판단한다.

스냅은 약 120–180 ms 동안 튕김(bounce) 없이 애니메이션한다. 이 애니메이션은 재생, 원본 프레임 표시, 3D 렌더링을 막아서는 안 된다. HUD Size, Background, 불투명도와 이에 준하는 시각 설정은 HUD 메뉴에 남겨 둘 수 있으며, 모서리 위치 메뉴 동작은 제거해도 된다. 드래그가 끝나면 일반적인 뷰포트 상호작용이 재개된다.

### 주석 용어

결과 주석 컨트롤/메뉴가 주석 모드와 라벨 내용을 제어하므로, 그 이름을 **Joints**에서 **Annotations**로 바꾼다. 별도의 지오메트리 표시 체크박스 **Joint**는 그대로 유지하며, 이는 관절 렌더링을 제어하고 주석 메뉴가 아니다.

### 용어 매핑

| 기존 UI 문구/컨트롤 | 첫 사용자용 문구/컨트롤 |
| --- | --- |
| Checkerboard Reference (calibration 옵션) | Manual Focal |
| Reference Focal | Focal (px) |
| Joints (주석 메뉴) | Annotations |
| 별도의 Overlay 및 Split 버튼 | 배타적 Overlay/Split 세그먼트 토글 |
| Speed 드롭다운 | Speed 스테퍼 |

`checkerboard_reference`는 계속 유효한 내부 ID이다. 사용자에게 보이는 calibration/구성/결과 이름은 Main Window와 Viewer 전반에서 **Manual Focal**로 정규화하며, 과거 표시 이름의 표시 전용 정규화도 포함한다. 저장된 메타데이터나 파일 이름은 절대 다시 쓰지 않는다. 선택된 **Reference**라는 Viewer 개념과 `[REFERENCE]` 배지는 바뀌지 않으며, focal 값과 의미상 함께 묶인 상태를 유지한다(예: **Manual Focal 1500 px [REFERENCE]**).

### 첫 사용자 승인

구현 후, 이 피드백을 제공한 팀원이 변경 사항에 대한 사전 설명 없이 전체 흐름(실행, 미디어 선택, 구성, 처리 시작, 대기, 결과 열기, 재생, 3D 검사)을 다시 수행한다. 목표는 설명 없이도 성공적으로 사용하는 것이다. 애플리케이션을 사용해 본 적 없는 두 번째 팀원과 같은 작업을 반복하는 것이 바람직하며, 그가 코칭 없이 주요 동작을 찾고, Manual Focal을 이해하고, Add Configuration의 위치를 찾고, 결과 컨트롤을 조작할 수 있는지 관찰한다.

이번 pass에는 새로운 과학적 기능, 지표, 추론 동작, calibration 모델, confidence 유형, 재생 동작이 포함되지 않는다. 동일 원본 결과 동작, `.cfh` 호환성, C-2B/C-2C viewer 동작, 과학적 데이터 및 confidence 의미, 확립된 모든 좌표/지표 계약을 보존한다.

## Phase C Physical / Hand 3D space 명확화

단일 `.cfh`와 다중 결과 비교에 사용되는 통합 Viewer는 두 개의 표시 작업 공간(workspace)을 제공하며, 기본값은 **물리**(Physical)이다. Physical은 고정된 카메라 공간 경계 X/Y [-1, 1] m, Z [0, 2] m를 사용한다. 표시 규약은 X 오른쪽, Y 위쪽, Z 앞쪽이며, 표시용 Y는 원본 카메라 Y의 부호를 반대로 한 값이다. canonical 저장 데이터는 계속 미터 단위의 X 오른쪽, Y 아래쪽, Z 앞쪽이며, 보기 컨트롤로 다시 쓰이지 않는다.

**손**(Hand)은 선택한 GT 결과(단일 결과 모드에서는 유일한 결과)에서 검출된 유한(finite) 지오메트리로부터 캐시된 강건한 전체 시퀀스 경계를 사용한다. 후보 결과는 그 경계에 영향을 주지 않는다. 이 공간은 여백을 둔 백분위수 범위, 프레임 중심 이상치 필터링, 최소 범위(span), 적응형 미터법 격자 간격을 사용한다. 유효한 reference 지오메트리가 없으면 Physical 경계를 사용한다. 두 작업 공간 모두 재생 프레임을 따라가지 않는다.

숫자 **라벨**(Labels) 표시 여부는 격자와 축의 표시 여부와 독립적이다. Physical/Hand 전환과 GT 선택은 현재 프레임과 카메라를 유지한다. **GT에 맞춤**(Focus GT, 단일 결과에서는 **손에 맞춤**(Focus Hands)으로 표시)은 전체 비디오 기준 reference 손 프레이밍을 적용하고, **공간 개요**(Space Overview)는 활성 지표 작업 공간을 프레이밍하며, **전체 맞춤**(Fit All)은 유한한 보이는 현재 프레임 지오메트리를 프레이밍한다. 작업 공간과 Labels 상태는 Overlay, Split, 기존 분리된 결과 패널이 공유한다.

## Phase D.1 Unified Panel Ordering Foundation

- 안정적인 표시 식별자는 `source-media`, `overlay-3d`, `result:<configuration_id>`이다. 표시 이름, 색상, 목록 위치, 현재 GT 선택은 식별자를 정의하지 않는다.
- Overlay에는 Source Media와 합성 Overlay 3D 뷰의 두 패널이 있다. 초기 순서는 Source Media 다음 Overlay 3D이며, 사용자는 결과 순서와 별개로 이 둘을 바꿀 수 있다.
- Split에는 Source Media와 결과마다 하나씩의 패널이 있다. 초기 순서는 Source Media를 먼저, 그다음 선택한 GT, 그다음 안정적인 구성 순서의 다른 결과들이다. 이후 Source Media는 어느 슬롯으로든 이동할 수 있다.
- 결과 순서는 Overlay HUD, Split 결과 패널, Results 메뉴가 공유한다. HUD에서 순서를 바꿔도 Source Media의 Split 슬롯은 유지된다. Overlay의 좌우 패널 순서는 독립적으로 유지된다.
- GT 우선(GT-first)은 사용자가 결과나 Split 패널의 순서를 명시적으로 바꾸기 전까지의 초기화 정책이다. 그 전에는 GT를 바꾸면 맨 앞의 결과가 갱신된다. 사용자가 순서를 바꾼 이후에는 GT가 바뀌어도 패널을 옮기지 않고 의미, 배지, 색상, 지표만 갱신한다.
- 드래그 삽입은 실제 HUD 그룹 지오메트리 또는 Split 패널 지오메트리를 사용한다. 클릭, 동일 순서로의 삽입, Escape, 활성 표면 밖으로의 드롭은 순서를 바꾸지 않는다. 숨겨진 결과도 식별자와 순서 슬롯을 유지한다.
- 순서 변경은 기존 표시 표면을 reparent하면서 원래의 원본 위젯, GL 뷰, 결과 배열, provider, 프레임/재생 상태, 카메라, HUD, 주석을 유지한다. 추론을 실행하거나 `.cfh` 데이터를 수정하지 않는다.
- 이전의 Source Media 고정 Split 요구 사항과 HUD 전용 GT 우선 표시는 이 절로 대체된다. D.2의 개별 Detach/Reattach와 D.3의 분리 작업 공간 동기화 및 원본 화면비 작업은 계속 보류한다.

## Phase C.1A Workspace Geometry and Controls 명확화

Physical과 Hand 작업 공간은 모두 세 개의 격자 평면, 축선, 숫자 눈금 라벨, 작업 공간 개요 프레이밍에 대한 공통 미터법 정의로 중심이 맞춰진 정육면체를 사용한다. Physical은 고정된 카메라 공간 경계를 유지하고, Hand는 강건한 전체 시퀀스 경계를 도출하여 정육면체로 확장한다. 숫자 라벨은 스케일에 상대적인 오프셋을 사용하며 0은 `0 cm`로 표시한다. 작업 공간이 바뀌면 라벨을 제거하고 다시 생성하여 오래된 그래픽이 쌓이지 않게 한다. Labels 컨트롤은 격자 및 축의 표시 여부와 독립적인, 접근 가능한 On/Off 스위치이다. View, Space, Labels, Pin은 팔레트를 인식하는 주요 컨트롤 띠(strip)로 묶는다. 이 명확화는 canonical 결과 배열이나 확립된 카메라/프레임 동작을 변경하지 않는다. 기본 Windows 시각 승인은 아직 대기 중이다. 카메라 상호작용 변경과 분리 뷰 재설계는 이후 작업에 속하며 이번 명확화에서 암시하지 않는다.

## Phase C.1A Fix Pass: 작업 공간 배치와 Space 중심

모든 Physical 격자 평면이 볼륨의 중점을 공유한다는 이전 C.1A 기대는 대체된다. Physical 경계는 X/Y [-1, 1] m, Z [0, 2] m로 유지되며, 볼륨 중심은 원본 (0, 0, 1 m)이다. Physical XY 평면은 Z=0에, XZ는 Y=0에, YZ는 X=0에 있다. Physical 축은 원본 원점 (0, 0, 0)을 지나는 전역 카메라 공간 축을 따른다. 모든 reference 평면은 2 m × 2 m로 유지된다. Hand 평면과 같은 길이의 축은 선택한 GT 정육면체를 중심으로 유지된다. Space가 바뀌면 거리와 방향은 고정된 채 orbit 중심이 활성 작업 공간의 중심으로 이동하며, 프레임과 재생 상태는 고정된다. 주요 컨트롤 컨테이너는 투명하고 개별 컨트롤은 팔레트를 인식한다. 이번 pass는 카메라 preset을 재설계하지 않으며, 그것은 C.1B 작업으로 남는다. 기본 Windows 검토에서 이전의 Physical 배치 오류가 확인되었으므로 이 수정은 여전히 사용자 검토가 필요하다.

## Phase C Final: 카메라 상태, 컨트롤, 대비, GT 전환

Comparison Viewer는 3D Space마다 중심, 거리, 방위각(azimuth), 고도(elevation)를 포함한 독립적인 카메라 자세 하나를 유지한다. 첫 Physical 자세가 실제 초기 뷰이다. Hand에 처음 들어갈 때는 해당 Space의 정책으로 프레이밍을 초기화하고, 이후 전환에서는 각 Space의 마지막 자세를 복원한다. GT를 바꿔도 카메라를 움직이지 않는다는 이전 Phase C 정책은 아래의 **Phase D.1 Camera Center Fix**로 대체된다. 다른 GT를 선택하면 각 Space의 방위각과 고도는 유지한 채, 별도의 프레이밍 정책으로 저장된 두 Space 자세를 모두 갱신한다. Physical reference 지오메트리는 고정되고 Hand 경계는 선택한 GT를 따른다. Focus GT, Space Overview, Fit All은 서로 구별되는 카메라 동작으로 유지한다.

방향 컨트롤은 **정면**(Front), **왼쪽**(Left), **오른쪽**(Right), **위**(Top)이다. 이들은 중심과 거리를 보존하면서 방향만 바꾼다. 뷰포트 위에 겹쳐 그리는 일반 텍스트는 모든 애플리케이션 테마에서 일관되게 밝은 전경색을 사용하며, 주요 컨트롤은 투명하게 유지한다.

지표 방향이 reference에 의존하므로, Comparison 지표는 순서가 있는 `(reference result ID, candidate result ID)` 쌍으로 캐시한다. 캐시되지 않은 작은 작업은 인라인으로 계산하고, 더 큰 GT 변경은 단일 백그라운드 워커를 사용한다. 새 GT의 지표가 대기 중인 동안에는 오래된 지표를 지운다. 대체된 선택의 결과는 쌍 캐시를 채울 수는 있지만 현재 GT에 표시되는 지표를 대체할 수는 없다. 지표 공식과 canonical 결과 데이터는 변경되지 않는다.

자동화된 Phase C Final 검증 범위는 `VALIDATION_CHECKLIST.md`에 기록되어 있다. 기본 Windows 시각/재생 승인은 아직 대기 중이며, offscreen 테스트 통과는 수동 승인으로 인정되지 않는다. Phase D 패널 작업 공간 작업은 계속 보류한다.

## Phase D.1 Fix Pass: 패널 상호작용과 적응형 레이아웃

최상위 Source Media, Overlay 3D, Split 결과 패널의 헤더와 드래그 버튼은 제거되며, Split 원본 Source Media의 중복 제목도 제거된다. 기존 원본 및 GL 위젯은 안정적인 패널 표면에서 계속 호스팅된다. Overlay 패널은 splitter 구분선 위의 간략하고 접근 가능한 컨트롤로 서로 바꾸며, 바꾸기는 두 슬롯 크기와 기존 viewer 상태를 보존한 채 패널 내용을 교환한다.

Split 모드에서는 Source Media나 결과 뷰포트에서 시작하는 Shift + 왼쪽 버튼 드래그가 해당 패널을 이동시킨다. 이 제스처는 누르는 시점에 가로채며, 따라서 Shift 없이 GL을 드래그하면 카메라 제어가 그대로 유지된다. hover 중인 셀이 드롭 대상이며, 원본 자신의 셀로 이동하는 것은 동작 없음(no-op)이고, Split 작업 공간 밖에서 놓거나 Escape를 누르면 취소된다. 원본 셀과 대상 셀은 즉각적인 팔레트 강조 피드백을 받으며, 완료 또는 취소 시 해제된다. HUD 결과 순서 변경은 기존 드래그 동작을 유지하고 렌더링된 삽입 경계에 삽입 표시를 보여 준다. 이는 정적인 표시이며 Phase E 애니메이션을 의미하지 않는다.

Split 그리드는 표시 여부가 바뀌거나 디바운스된 크기 변경이 있은 뒤, 현재 보이는 패널과 사용 가능한 뷰포트 지오메트리를 기준으로 다시 계산된다. Source Media는 항상 포함되며, 숨겨진 결과는 복원을 위해 식별자와 순서를 유지한다. 그리드 stretch, 최소 제약, 셀 소속은 결과 데이터나 GL 위젯을 다시 만들지 않고 갱신된다. D.1이 사용자 승인을 받으려면 기본 Windows 검토가 아직 필요하다. HUD 스냅 여백/반동, HUD 오른쪽의 남는 공간, GT 배지 높이, 순서 변경 애니메이션은 Phase E 다듬기로 남는다. D.2와 D.3은 계속 보류한다.

### Phase D.1 Rendering Regression Fix & UI Stabilization (2026-11-07)

네이티브 재현으로, Split 표면이 최종 그리드에 삽입되기 전에 부모 없이 표시되는 문제가 확인되었다. 이로 인해 `QOpenGLWidget`이 별도의 최상위 컨텍스트 아래에 일시적으로 노출되었고, 이후 reparent하면서 컨텍스트/FBO 소유권이 바뀌었다. 수정 내용은 표면을 표시하기 전에 소유 그리드에 먼저 삽입하고, reflow 중 유지되는 표면에 대해서는 hide/show 주기를 피하는 것이다. pyqtgraph의 프로세스 전역 셰이더 캐시를 초기화하거나 monkey-patch하지 않는다. 저장된 `.cfh` 결과를 이용한 기본 Windows 점검에서 유효한 GL 프레임버퍼, reflow와 상호작용 중에도 안정적인 컨텍스트, GL 오류 및 pyqtgraph draw 경고 없음이 관찰되었다. Detach All은 이제 렌더링 가능한 초기 창 크기를 할당한다. Overlay splitter는 구분선 위에 4 논리 픽셀 핸들과 간략한 팔레트 인식 Qt 페인팅 양방향 화살표 컨트롤을 사용한다. 이는 구현과 자동화/네이티브 하니스 증거만을 기록한 것이며, Phase D.1은 여전히 사용자의 시각 및 상호작용 승인 대상이다. 자세한 검증 기록과 보류된 작업은 `VALIDATION_CHECKLIST.md`를 참고한다.

### Phase D.1 Final Fix: Adaptive Grid & Overlay Divider UX (2026-11-07)

Split 레이아웃은 1부터 보이는 패널 수까지의 후보 열 개수를 평가한다. 각 후보에 대해 340×260 최소 셀, 실제 뷰포트, 레이아웃 여백, 간격을 사용하여 필요한 크기를 계산한다. 결정적(deterministic) 점수는 불필요하게 행이 쌓이거나 세로 스크롤이 생기지 않도록 세로 초과(overflow)에 가로 초과보다 1.5배 큰 가중치를 두고, 이어서 셀 화면비가 적당히 가로로 긴 1.4:1 목표에서 벗어난 정도, 마지막 행의 사용하지 않는 위치, 마지막으로 초과 행 수에 불이익을 준다. 이로써 개수별 분기 없이, 일반적인 1280×720 가로 Viewer에서 패널 5/4/3/2/1개에 대해 각각 3×2, 2×2, 2×2, 2×1, 1×1의 예상 레이아웃을 얻는다. 더 많은 패널 수와 다른 뷰포트 형태에서도 같은 후보 점수 계산을 사용하며, 최소 셀 크기가 들어맞지 않으면 스크롤을 유지한다. 행 우선(row-major) 패널 식별자/순서와 기존 위젯 인스턴스는 숨김/복원, 순서 변경, 크기 조절 전반에서 안정적으로 유지된다.

Overlay는 정확히 세로로 배치된 3 논리 픽셀 원형 점 세 개(중심 간 간격 5 논리 픽셀)를 가진 8 논리 픽셀 가로 `QSplitter` 핸들을 사용한다. 구분선 배경은 팔레트 `Window` 역할로, 점은 `WindowText`로 칠하며 상속된 기본 핸들 장식은 사용하지 않아, Light/Dark/System 팔레트와 장치 픽셀 비율에 관계없이 그립이 뚜렷하게 구분된다. 왼쪽 드래그는 기본 크기 조절 상호작용으로 유지된다. 오른쪽 클릭은 `Swap`이 있는 작은 컨텍스트 메뉴를 연다. 메뉴를 닫으면 아무 일도 일어나지 않는다. Swap은 기존 Source Media 및 Overlay 3D 표면의 순서를 바꾸며 splitter 슬롯 크기와 Viewer 상태를 보존한다. 떠 있는 버튼은 없으며 왼쪽 클릭으로 바꾸는 동작도 없다.

현재의 결합된 Detach All 창은 임시이다. Phase D.2에서는 분리된 패널(Source Media와 각 결과)마다 독립된 창 하나, 개별 Detach/Reattach, 안전한 GL 소유권을 제공할 것으로 예상된다. 이는 명시적으로 보류한다. D.3 동기화/화면비 작업, Phase E HUD/애니메이션 다듬기, Phase F/G, 릴리스 패키징도 보류한다. 네이티브 테스트 증거와 남은 사용자 검토는 `VALIDATION_CHECKLIST.md`에 기록되어 있다.

### Phase D.1 Stabilization: GT Camera Focus and Playback During Resize (2026-11-09)

과거 D.1 Stabilization 동작은 저장된 두 Space 자세 모두에 동일한 전체 비디오 손 대상과 거리를 할당했다. **그 공유 중심 정책은 아래의 Phase D.1 Camera Center Fix로 대체된다.** GT 선택이 카메라를 그대로 둔다는 이전 Phase C 및 Phase 2.1 문구도 대체된다.

저장된 4개 결과 세트 `2_screw`를 이용한 네이티브 Windows Qt 측정에서, 디코딩된 원본 프레임이 이미 캐시되어 있는데도 Source Media 페인팅에서 `QImage` 변환/복사 작업이 반복되는 것이 확인되었다. 이제 캔버스는 해당 원본 프레임에 대해 소유한 `QImage`를 유지하며, 원본 프레임이 바뀔 때만 다시 만든다. 동일 조건의 2초 재생/크기 조절 하니스에서, 크기 조절 중 Source Media 페인트 시간은 이전 복사 방식의 평균 2.614 ms / 최대 3.216 ms에서 이미지 재사용 시 1.600 ms / 1.821 ms로 바뀌었고, 두 실행 모두 원본/3D 표시는 프레임 59/59에 머물렀다. 운영 환경의 재생 시계와 속도는 변경되지 않는다. 네이티브 Qt 레이아웃 크기 조절 측정과 남은 사용자 승인은 `VALIDATION_CHECKLIST.md`에 자세히 기록되어 있으며, 이것이 보류된 단계를 완료하거나 사용자 승인에 해당하는 것은 아니다.

### Phase D.1 Camera Center Fix (2026-11-09)

GT 선택은 각 Space의 카메라 정책에 따라 저장된 각 Space 자세를 갱신한다. **Physical Space**는 선택한 GT의 강건한 전체 비디오 손 프레이밍 대상을 중심으로 하고 그 프레이밍의 거리를 사용한다. 격자와 축은 카메라 공간 좌표에 고정되어 있다. **Hand Space**는 선택한 GT 작업 공간에 대해 실제로 렌더링되는 세 축의 교점을 중심으로 한다. 거리는 활성 뷰의 FOV와 화면비를 사용하여 최종 표시 공간 작업 공간 꼭짓점에 맞춘다. 이는 정육면체 확장, Z 보정, 결정적 fallback을 포함한 최종 `WorkspaceGeometry`를 사용하며, Hand 축 교점의 대용으로 손목 대상을 사용하지 않는다.

축 교점은 별개의 작업 공간 속성으로 제공되며, 렌더링되는 축을 만드는 데 사용되는 것과 동일한 원본/표시 공간 점이다. GT 변경과 Hand에 처음 들어갈 때 해당 정책이 적용된다. GT를 바꾸지 않고 Space만 전환하면 사용자가 조정한 각 저장 자세가 독립적인 방향을 포함해 복원된다. Focus GT는 의도적으로 두 Space 모두에서 손을 대상으로 하며, Space Overview는 현재 작업 공간을 프레이밍하고, Fit All은 유한한 보이는 현재 프레임 결과 지오메트리를 계속 프레이밍한다. 결과 배열과 과학적 좌표는 변경되지 않는다.

### Phase D.1 Playback Resize and HUD Insertion Marker Fix

활성 재생 중에는 Overlay splitter 드래그 처리가 구분선 갱신을 최대 30 Hz로 합친다(coalesce). 일시정지 상태의 크기 조절은 합치지 않는다. 합치기가 구분선을 사용자가 놓은 위치에 미치지 못하게 남겨 두지 않도록, 놓을 때 마지막 포인터 위치를 적용한다. 이는 실시간 크기 조절과 원본/3D 동기 표시를 유지하면서 크기 조절로 인한 OpenGL 다시 그리기를 줄인다. HUD 삽입 표시와 드롭 슬롯은 높이가 다른 그룹을 포함하여, 본문 기준의 실제 결과 그룹 경계를 사용하며, 표시는 HUD 본문 안으로 잘리고 내용 가장자리에서 안쪽으로 들어가 있다. 저장된 결과, 카메라 정책, 재생 시계, 추론 데이터는 다시 쓰이지 않는다.

웜 캐시(warm-cache) 네이티브 측정에서, 동일한 1.6초 연속 드래그 실행 기준으로 크기 조절 이벤트가 82에서 31로, GL 페인트가 131에서 85로 줄었다. 이벤트 루프 p95는 21.57에서 18.19 ms로, 재생 틱 p95는 31.01에서 25.67 ms로 줄었다. 두 실행 모두 건너뛴 프레임은 없었다. 이후 일반 Qt 애플리케이션 이벤트 루프를 사용한 콜드 provider 조사에서는 이전에 있었던 것처럼 보이던 프레임 0 정지가 재현되지 않았다. 이전 관찰은 Python 쪽에서 QtTest 이벤트를 반복적으로 폴링하여 해당 하니스의 디코드 워커를 굶겨(starve) 발생한 것이며, 제품의 교착(deadlock)에 대한 증거가 아니다. 네이티브 저장 결과 재생은 정상적으로 진행되었고 Source Media와 3D가 동기화된 채로 유지되었다. 조건과 한계는 `VALIDATION_CHECKLIST.md`에 기록되어 있다. 이는 사람의 시각적 승인을 입증하지 않는다. D.2, D.3, E, F, G, 릴리스 작업은 계속 보류한다.

### Phase D.1 HUD Layout Stability Fix

순서만 바뀌는 변경은 이제 기존 결과 그룹 위젯을 Overlay 본문 레이아웃 안에서 이동시킨다. 이는 위젯의 식별, 현재 맞춰진 글꼴, 배지 크기, 카드 지오메트리, 맞춤 시그니처(fit signature)를 보존한다. 내용, 설정, 뷰포트가 바뀌지 않았으므로 순서 갱신은 HUD 위치 재조정/재맞춤을 건너뛰며, 주석은 여전히 갱신하고 HUD를 주석 위로 올린다. 구성/reference 변경이나 HUD/내용 설정 변경은 계속 일반적인 재구성 및 맞춤 경로를 거친다. 네이티브 Qt 페인트/레이아웃 추적에서, 포인터 이동 없이 놓기 전, 놓는 동안, 놓은 직후, 대기 중인 이벤트와 idle 상태를 거치는 동안 안정적인 모양이 유지됨을 확인했다. 콜드 캐시 재생 조사와 그 정정된 해석은 아래의 Phase D.1 결과에 기록되어 있으며, 이번 pass는 재생, 미디어, 카메라, 과학적 결과 동작을 변경하지 않는다. 사용자의 시각 확인은 아직 대기 중이다.

### Phase D.1 Cold-cache Playback Investigation (2026-11-09)

이전에 있었던 것처럼 보이던 프레임 0 정지는 일반 네이티브 Qt 이벤트 루프 아래에서 새 provider로 재현되지 않았다. 진단 하니스에서 Python 쪽의 반복적인 `QTest.qWait()`/`processEvents()` 폴링이 워커를 굶겼으며, 그 관찰은 대체되었고 확인된 애플리케이션 실패로 취급하지 않는다. 이제 결정적 테스트가 이벤트로 초기 프레임 0을 막고, 대기 중에 프레임 2를 요청한 다음, 디코드를 풀어 주고 오래된 프레임 0 완료가 무시되며 프레임 2가 결국 Source Media와 3D에 나타나는지 검증한다. 증거로는 운영 환경의 재생이나 디코더 변경을 정당화할 수 없었다.

네이티브 실행은 추론 없이 기존의 읽기 전용 `2_screw` `.cfh` 결과 네 개와 원본 비디오(364프레임, 1920×1080, 약 30 FPS)를 사용했다. 각 실행은 디코딩된 프레임 캐시가 비어 있는 새로 만든 provider를 사용했으며, Windows 파일 시스템 캐시는 비우지 않았다. 새로 만든 Overlay 1× 실행 세 번과 프레임 0이 준비될 때까지 기다린 뒤 재생하는 실행이 모두 진행되었으며, 처음 진행된 표시는 Play 후 0.25–0.50초에 나타났다. Viewer를 연 뒤 Play까지 걸린 시간은 1.20–1.73초였지만, 보이는 Viewer에서는 프레임 0이 이미 준비되어 있었으므로 이는 디코드 지연 시간을 분리하여 측정한 값이 아니다. 새로 만든 Split 1.5× 실행도 진행되었다. 일시정지 상태에서 프레임 120으로 탐색(seek)하면 0.75초 이내에 정확히 Source/3D 프레임 120이 표시되었다. 대기 중인 탐색 도중 일시정지/재개하면 마지막으로 표시된 프레임에서 재개한 뒤 진행되었으며, 이것이 현재 동작이다. 재생 중 Overlay/Split 전환과 GT 전환은 Source/3D 동기화를 유지했고, 활성 디코딩 중에 닫으면 워커와 FFmpeg 프로세스가 중지되었다. 이러한 자동화된 네이티브 관찰은 사용자의 시각/재생 승인을 대체하지 않는다.


### Phase D.2 Independent Detach, Reattach & Composable Multi-Window Workspace (2026-11-09)

이 절은 독립적인 패널별 창과 분리된 구성을 보류했던 이전 D.1 노트를 대체한다. 안정적인 작업 공간 모델은 Qt 위젯 소유권과 별개로 논리적 소속을 관리한다. 정확히 하나의 `source-media` 패널과 구성(configuration)마다 하나의 `result:<configuration_id>` 패널이 메인 또는 분리된 그룹 중 하나에 속한다. 분리된 그룹은 단일 Source 패널, 단일 결과, 진정한 다중 결과 3D 오버레이, 또는 Source와 3D 오버레이 하나를 나란히 놓은 형태로 결정적으로 구성된다. Detach All은 Source용 창 하나와 현재 보이는 결과마다 창 하나를 만든다. 결과 표시 여부는 소유권과 독립적으로 유지된다.

Split에서 Shift-드래그하여 바깥에서 놓으면 패널이 분리되고, 그리드 안에서의 순서 변경은 유지되며, Escape는 취소한다. Overlay HUD 결과 핸들은 HUD 안에서 순서를 바꾸고, 선택한 결과를 HUD 밖으로 분리/이동한다. Source에는 별도의 드래그 어포던스(affordance)가 있다. 분리된 창의 잡기 영역은 대상 피드백을 제공하고 그룹 간 구성을 지원하며, Source와 결과가 함께 있는 그룹은 크기 조절 가능한 splitter를 사용한다. 결과를 오버레이에서 꺼낼 수 있고 Source를 분리할 수 있다. 분리된 창을 닫으면 그 구성원이 다시 붙고(reattach), Reattach All은 통합 Viewer를 복원한다. 기존의 단일 재생 시계, 디코딩된 원본 provider, 공유 컨트롤, 선택한 GT, Space, 프레임이 계속 권위(authoritative) 있는 기준이다. 애플리케이션을 종료할 때는 분리된 창을 다시 붙이지 않고 해당 창과 리소스를 정리한다.

카메라 연동(linking)은 기본적으로 켜져 있으며 활성 3D 뷰포트를 모두 동기화한다. 꺼져 있으면 각 뷰포트는 분리, 결과/그룹 병합(Source만 있는 창에 결과를 드롭하는 경우 포함), 꺼내기(extraction), 다시 붙이기 전반에서 자신의 카메라 자세를 유지한다. Link Cameras를 켜면 선택한 GT의 뷰포트/그룹을 즉시 권위로 사용한다. GT와 Space는 전역이며, 카메라 자세는 표시 상태이다. 네이티브 시작 시에는 QApplication을 만들기 전에 Qt 공유 OpenGL 컨텍스트를 활성화하여, 여러 최상위 창에서 pyqtgraph 셰이더가 유효하도록 보존한다.

구현과 네이티브 하니스 점검은 `VALIDATION_CHECKLIST.md`에 기록되어 있다. 이번 pass에 대한 자동화/네이티브 검증은 완료되었으며, 실제 Windows 사용자 상호작용과 시각 승인은 여전히 필요하다. Phase D.3, E, F/G, 릴리스 패키징은 계속 보류한다.
