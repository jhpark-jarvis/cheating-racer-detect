# cheating-racer-detect

### Source-Time-Preserving Dashcam Review

원본 시각과 관측 근거를 보존하는 블랙박스 분석·검토 연구 프로토타입.

## Abstract

Windows에서 주행 MP4를 [전체 탐색](scripts/road_scan.py)해 차량이 차선 경계를 통과한 것으로 보이는 구간을 클립으로 저장합니다. [차량별 검토](scripts/road_review.py)에서는 주황색 점멸 위치와 후면 램프 후보를 대조합니다. 차선 변경과 방향지시등 사용 여부는 사람이 검토합니다. 별도의 사건 엔진은 명시된 관측을 재생하고 후보 묶음을 검증합니다.

**Keywords** — dashcam · variable frame rate · multi-object tracking · temporal observation · human review

![주행 관측·램프 시계열·검토 결과의 개념](assets/figures/concept-scene.png)

*Figure 1. AI 생성 개념도. 실제 주행 영상·탐지 결과·구현된 GUI가 아닙니다.*

## 1. Scope and Architecture

목표 흐름은 `영상 → 차량·차선 이력 → 변경 후보 → 램프 시계열 → 사람의 검토 → 클립 저장`입니다. 첫 평가 대상은 주간·맑음·전방 카메라에서 앞/대각선 앞 차량의 후면이 보이는 장면이며, 다른 조건을 영구 제외하는 것은 아닙니다.

![라이브러리와 목표 자동 분석의 구조](assets/figures/pipeline.png)

*Figure 2. AI 생성 구조도. 점선의 자동 차선·램프 모델과 화면 아이콘은 목표를 설명하며 구현된 결과가 아닙니다.*

| 기술 | 역할 | 현재 상태 |
| --- | --- | --- |
| Python 3.13 | CLI·계약·작업 제어·원본/파생 결과 기록 | 기본 패키지의 외부 의존성 없음 |
| FFmpeg / ffprobe | 컨테이너·PTS·디코딩·H.264/AAC 클립·검토 MP4 | 합성 영상·KITTI 재구성 영상 검증 |
| NumPy / OpenCV | 가변 dt 추적·원본 색상 영역 추출·점멸 분석 | `tracking` 선택 의존성 |
| PyTorch / YOLOX-s | 차량 탐지 후보 | 로컬 실도로 검토 도구·최종 모델 미정 |
| [RearModel](scripts/rear_model.py) | 승용차 후면 점수와 좌우 램프 중심 추정 | 구간 검토에서 선택적으로 표시 |
| UFLDv2 / RVLD | 프레임별 차선·시간 문맥 연구 | UFLDv2는 검토 도구에 연결, RVLD는 별도 실험 |
| Python 사건 엔진 | 차선 상대 위치·램프 시간 이력·후보/평가 | 명시적 입력 주입형 구현 |

미검출을 미점등으로 해석하지 않습니다. 추적 ID는 임시 식별자이며, 모델 점수·위치 예측은 위반 확률이나 실제 점멸 관측이 아닙니다.

## 2. Method

### 2.1 Source time and coordinates

정수 PTS와 time base를 유지하고 평균 FPS로 시각을 복원하지 않습니다.

```math
t_i=(PTS_i-PTS_0)\,time\_base,\qquad \Delta t_i=t_i-t_{i-1}
```

CFR/VFR·시작 offset·90도 단위 회전 metadata를 구분합니다. 분석은 coded raster를 사용하며 실제 전처리에서 적용한 회전만 좌표에 한 번 역변환합니다. 모델용 resize는 원본 픽셀의 관측 해상도를 늘리지 않습니다.

전체 시간축은 순차 검사하고 일반 경로에서 PTS/duration을 16바이트 레코드로 보관합니다. 조회·구간 선택은 immutable timeline과 이진 탐색을 사용합니다. 전체 보관량은 O(N)이며 프로세스 전체의 일정 RAM을 보장하지 않습니다. [미디어 구현](cheating_racer_detect/media.py)

### 2.2 Variable-dt tracking

운동 상태는 영상면의 `cx/cy/log(width)/log(height)`와 초당 속도입니다. 실제 Fraction dt의 전이·과정 잡음을 OpenCV KalmanFilter에 전달합니다. 기본 추적기는 IoU 후보 그래프의 **고유 1:1 연결**을 수락하고, 모호한 component의 이력을 종료합니다.

관측·예측·모호성을 분리하며 prediction-only를 램프/차선의 실제 차량 관측으로 사용하지 않습니다. 원본/시간/기하 변경·프레임 누락·오류/취소에서는 해당 이력을 폐기합니다. 임계치는 호출자가 명시하는 실험 정책이며 실차로 교정된 기본값이 아닙니다. [Tracker](cheating_racer_detect/tracking/tracker.py), [motion](cheating_racer_detect/tracking/motion.py)

| 실제 관측 | 위치 예측 | 중복·모호성 |
| --- | --- | --- |
| ![합성 실제 관측](assets/figures/observed.png) | ![합성 위치 예측](assets/figures/prediction.png) | ![합성 모호성](assets/figures/ambiguity.png) |

*Figures 3–5. 자체 합성 입력의 실제 renderer 결과. 주행 성능이나 운전자 신원 확인의 증거가 아닙니다.*

### 2.3 Lane and lamp evidence

차선 decoder는 같은 Frame의 UFLDv2 네 head·lane slot·존재 mask를 보존합니다. 차량 하단 y의 단면은 보이는 인접 anchor 구간 안에서만 보간합니다. 현재 구간 가시성·물리 경계 ID·자차 안정/도로 맥락·후면 자세는 외부 선언이며 자동 인식되지 않습니다. 시간 문맥으로 보완한 곡선을 현재 가시성으로 승격하지 않습니다. [decoder](cheating_racer_detect/analysis/lanes.py), [LaneSectionBridge](cheating_racer_detect/events/sections.py)

**자동 관측** · [점멸 분석기](scripts/road_signals.py)는 실제 검출된 차량 상자를 원본 해상도로 되돌려 좌우의 주황색 연결 성분을 찾습니다. 별도 램프 좌표 입력은 필요 없습니다. 다음 값은 실험용 조건입니다.

| 단계 | 후보가 되기 위한 조건 |
| --- | --- |
| 위치 | 차량 폭 ≥80px, 높이 ≥36px. 상자 높이의 20–75%에서 비슷한 상대 위치에 빛이 반복됨 |
| 시간 | 앞뒤 관측이 있는 발광이 각각 2표본 이상·0.10–0.65초. 시작 간격 0.45–1.10초로 2회 이상 반복 |
| 연속성 | 같은 추적 ID, 연속 프레임, 표본 간격 ≤150ms. 밝기 급변·광원 경합·다른 차량과의 광원 중첩에서 이력 분리 |
| 경계 통과 | 확인 시점까지 최근 4초 안의 연속 구간만 사용. 마지막 점멸 종료 후 1초 이내 |

좌우는 **화면 기준**입니다. 양쪽이 함께 점멸하면 별도로 표시하고, 양쪽의 반복 시각이 다르면 판정을 보류합니다. 적색 방향지시등은 놓칠 수 있고 반사광과 제동등도 오인할 수 있습니다. 실제 신호 상태 `signal`은 `unknown`으로 유지합니다.

**후면 램프 후보** · [위치 분석기](scripts/road_lamps.py)는 차량 상자 너비의 43–91%만큼 떨어진 적색 영역 두 개가 3프레임 이상, 0.1초 이상 안정적으로 보일 때 좌우 위치를 기록합니다. 상자 좌우 끝에 잘리거나 다른 차량과 겹친 영역은 제외합니다. 점멸 중 같은 쪽 램프 근처에서 2개 이상 표본이 일치했는지 표시합니다. 양쪽 적색이 동시에 밝은 구간과 중앙 상단 발광도 별도로 기록합니다. 위치를 확인하기 어려워도 원래 점멸 후보는 남깁니다.

**기록 입력** · [LampObservation](cheating_racer_detect/events/lamp_observations.py)과 [LampEngine](cheating_racer_detect/events/lamp.py)은 명시된 좌우 영역·가시성·신호 의미와 원본 밝기·PTS를 검사합니다. 자동 후보를 이 경로의 근거로 주입하지 않습니다. `no_blink_observed`는 지정된 관측창에서 점멸을 확인하지 못했다는 뜻입니다.

별도 시간 특징 연구는 원본 PTS·좌우 색/국소 대비·결측 mask를 제한 버퍼에 보관합니다. 품질 어댑터는 차량 안의 상대 ROI 이동·실제 지지 픽셀·좌우 겹침과 1픽셀 이웃의 밝기 민감도를 기록합니다. 이웃 픽셀은 관측 ROI를 대체하지 않으며 가림을 보간하지 않습니다. 주파수·기하/밝기 적합도는 진단이고 점멸 의미나 품질 확률이 아닙니다.

모델 입력 연구는 원본 PTS/ordinal·출처와 `N×2×9` 특징·`N×2×13` 품질·성분별 mask·좌우 status를 같은 창에 묶습니다. 불규칙 프레임 간격을 유지하고 결측 `0/False`와 실제 어두운 값 `0/True`를 구분합니다. NumPy view는 불변 bytes를 공유하며, 제출·누락·실패 누계는 현재 창의 관측 통계와 별도로 남깁니다.

**학습 기반 위치 추정** · 승용차 영역을 96×64로 축소합니다. [소형 CNN](scripts/rear_model.py)의 한 분기는 밝기 대비와 상대적인 적색 성분으로 후면 점수를 계산합니다. 다른 분기는 원본과 좌우 반전 영상에 같은 필터를 적용하고, 24×16 히트맵의 최댓값을 좌우 중심으로 복원합니다. 두 분기는 서로 다른 라벨로 학습합니다.

[단일 프레임](scripts/road_rear.py)은 원본 상자 80×36px 이상, 화면 경계와 떨어진 관측, 후면 점수 ≥0.90, 좌우 간격 ≥폭의 30%, 높이 차 ≤높이의 15%에서 표시합니다. 점수는 보정된 확률이 아닙니다.

**[시간축 안정화](scripts/road_rear_time.py)** · 같은 승용차의 원본 PTS를 따라 과거 관측만 참고합니다. 현재 프레임에 두 위치가 있어야 하며, 추정점은 색상 관측·점멸 이력·차선 후보에 사용하지 않습니다.

1. 현재 점수가 0.20 이상 0.90 미만이면 최근 4초 안에서 점수 ≥0.90인 관측 두 장 이상이 적어도 0.10초 간격으로 있어야 합니다. 각 관측의 외관과 두 위치가 현재와 가까워야 합니다. 보완한 결과는 다음 후면 판단의 근거가 될 수 없습니다.
2. 최근 0.20초 안에 0.10초 이상에 걸쳐 유사한 위치가 3장 이상이면 좌표별 중앙값과 현재 위치를 절반씩 반영합니다. 차량 중앙부의 12×8 색상 표본은 이력 비교에만 쓰고 분석 JSON에는 저장하지 않습니다.
3. 관측 누락, 0.15초를 초과한 간격, 다른 차량이 추정점을 덮는 경우, 외관·상자·두 위치의 급변에서 이력을 끊습니다. 외관 비교는 8비트 BGR 표본의 평균 절대 차이 ≤32와 상관계수 ≥0.50을 요구합니다. 실제 차량의 각도나 신원을 확정하지 않습니다.

### 2.4 Replay, batching and verification

![원본 검증·주입 입력 재생·결과 확정](assets/figures/input-replay.svg)

*Figure 6. 직접 작성한 입력·출처 재현 흐름. 모델 출력이나 외부 선언의 진위를 인증하는 도식은 아닙니다.*

입력 v1/v2/v3는 원본 해시·Frame·정책·명시 차선/램프 출처를 기록합니다. 재생은 원본 픽셀과 시각을 다시 대조하고 새 엔진으로 후보·램프 이력을 계산합니다. v2의 차선 출처와 v3의 램프 출처를 legacy의 미기록 상태와 구분하며, canonical 입력·목록/후보 해시를 보존합니다.

일괄 내보내기는 다음 순서로 처리합니다.

1. 관측 입력을 한 번 재생하고 명시한 후보 번호를 검증합니다.
2. 내부적으로 시간순 구간을 계획하고, 중첩·인접 구간을 최대 120프레임으로 묶습니다.
3. 배치 소유 readonly 픽셀 창을 재사용합니다. 기존 분석 창이 더 유리하면 큰 병합 창으로 교체하지 않습니다.
4. 사용자 선택 순서의 결과를 구성하고, 공유 자원 정리 후 전체 batch를 확정합니다.

후보 경로·`candidate_indices`·출력 목록은 사용자가 지정한 순서를 유지합니다. 원본 SHA/전체 디코딩과 각 파생 결과의 독립 검사는 생략하지 않습니다. 오류·취소·정리 실패 시 일부 후보만 성공으로 게시하지 않습니다. [배치 구현](cheating_racer_detect/events/replay.py), [픽셀 창](cheating_racer_detect/pixels.py)

후보마다 `candidate.json`, 원본 클립, 무음 coded-view `review.mp4`, 프레임별 원본↔검토 시각 매핑을 제공합니다. 원본 클립의 음성·회전과 검토 MP4의 관측 표시를 구분합니다. 후보 목록은 모든 후보·예정 맥락과 선택적 차선/램프 진단을 제공하며, 입력 사유는 실제 가시성/관측 coverage의 인증이 아닙니다.

[`verify_batch`](cheating_racer_detect/events/verify.py)는 고정 상대 참조·JSON/미디어 해시·실제 PTS/마지막 duration·회전·AAC 시각을 읽기 전용으로 재검사합니다. 선택한 원본을 제공하면 새 원본 재생 결과도 대조합니다. 목록 검증은 offline 일관성 확인과 원본 재생 검증을 구분합니다. [목록/진단 검사](cheating_racer_detect/events/listing.py)

### 2.5 Evaluation

![미탐과 unknown을 포함하는 평가 예시](assets/figures/assessment-coverage.svg)

*Figure 7. 직접 작성한 설명용 예시. 3/4·2/4·1/4는 프로젝트의 측정 정확도가 아닙니다.*

사건은 방향·시간 bracket과 명시한 일대일 대응 정책으로 평가합니다. 신호 confusion/unknown과 미탐을 포함한 coverage를 보고하며, 보류·미검출을 분모에서 빼지 않습니다. 학습/교정/평가는 주행 세션·차량 단위 분리를 고려해야 합니다. 실영상 GT와 제품 수락 수치는 미정입니다. [평가 구현](cheating_racer_detect/events/evaluate.py)

## 3. Model Research

| 후보 | 확인한 범위 | 남은 검증 |
| --- | --- | --- |
| [YOLOX-s](https://github.com/Megvii-BaseDetection/YOLOX) | COCO 탐지 후보·로컬 CPU/GPU·KITTI 차량 검출과 추적 연결 | 독립 주행 세션의 ID 유지·외관 특징의 차량 식별력 |
| [UFLDv2 ResNet-18](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2/tree/c903880678454dfd9b55a63022368db05c00bc6d) | 공식 CULane checkpoint의 제한 CPU/strict 로딩·합성 CPU/GPU·실제 디코딩 42회 CPU forward와 네 head 후처리 연결 | 실차 정확도·가시성/물리ID·차선 변경 수락 |
| [RVLD](https://github.com/dongkwonjin/RVLD/tree/4d90de138bc0122f6019cd73e452ad1955f42876) | model-only 360텐서 strict·합성 영상의 학습 CPU/후처리·원본 PTS/좌표·상태 초기화·attention 행 타일 비교 | 전체 imgaug 환경·GPU·실차 가시성/물리 ID·정확도 |
| [CLRNet](https://github.com/Turoad/CLRNet) / [CLRerNet](https://github.com/hirotomusiker/CLRerNet) | 위치 정밀화·confidence 대안의 원저자 자료 비교 | Windows/native extension·정확한 선택 파일의 조건 |
| [LaneTCA](https://github.com/Alex-1337/LaneTCA) | 시간 attention·메모리·의존성 정적 비교 | 가중치/전체 실행·실제 시간과 상태 초기화 |
| [DeepSignals](https://arxiv.org/abs/1905.01333) / [LISA](https://cvrr.ucsd.edu/vehicle-lights-dataset/) / [TLD](https://arxiv.org/abs/2409.02508) | 시공간 신호·램프 위치/가시성·라벨 의미 비교, 별도 원본 PTS 특징/결측 버퍼·제어 반례 | 정확한 자료/모델 접근·권리·실차 좌우/브레이크/반사/unknown 평가 |

최종 모델은 미채택입니다. 논문의 벤치마크 수치를 이 프로젝트의 성능으로 사용하지 않습니다. 행 타일·램프 특징/품질/시계열 입력과 시간 모델은 격리 연구이며 공개 자동 추론 명령에 연결되지 않았습니다. 추정/보간은 관측 근거와 분리하고 기존 기본 경로를 유지합니다.

시간 모델은 같은 값/mask·실제 dt/elapsed·마지막 유효 관측까지의 시간/known을 받는 자체 소규모 구조로 비교했습니다. [GRU-D](https://arxiv.org/abs/1606.01865), [TCN](https://arxiv.org/abs/1803.01271), [mTAN](https://arxiv.org/abs/2101.10318)은 설계 참고이며 아래 구조는 원논문 전체 재현이 아닙니다.

| 미학습 CPU 구조 | 파라미터 | 호출 시간 중앙값 |
| --- | ---: | ---: |
| mask + dt-decay GRU | 4,512 | 14.24ms |
| causal TCN, dilation 1/2/4 | 5,216 | 1.77ms |
| elapsed-time causal attention | 5,057 | 2.20ms |

N=120·hidden=16·CPU 2 threads, 구조당 새 프로세스 3회·각 warmup1/측정5 조건입니다. 입력 준비를 제외한 eval/검사 포함 호출이며 GRU의 Python 순차 루프 등 구현 차이가 있습니다. **미학습 latent의 비용 비교**입니다. 공통 평가에서는 dt-GRU와 TCN을 우선 비교하며, attention은 더 긴 시간 문맥의 대안입니다.

![YOLOX·DeepSignals와 구현의 관계](assets/figures/research-context.svg)

*Figure 8. 원논문을 참고해 직접 작성한 도식. 논문 그림 복제·구현 완료·측정 성능을 뜻하지 않습니다.*

<details>
<summary>전처리·가중치·사용 조건</summary>

- **UFLDv2:** 고정 CULane config는 RGB resize 1600×533 뒤 아래 320행 crop·네 slot을 사용합니다. 원본 DALI/학습 utility 경로 대신 분리 구조에서 학습 가중치를 검사했습니다. 자체 색 패턴/단색 입력의 반응은 실차 GT가 아닙니다.
- **RVLD:** 원본은 RGB resize 640×504 뒤 상단 120행 crop·100개 y표본·상위6 SVD 계수를 사용합니다. 세 원본 checkpoint의 `weights_only=True` 로딩은 NumPy scalar 메타데이터 때문에 거부됐습니다. 허용 globals를 추가하지 않고 model 데이터만 분리해 제한 CPU 재로딩·strict 적용을 대조했습니다. U는 pickle 콜백 없이 `100×100 float32`로 변환했고, 원본 stride·유한값·표본 y54~383을 확인했습니다.
- **생성 구조:** RVLD backbone은 `weights=None`, U는 명시 입력입니다. U/pe/grid는 nonpersistent buffer이며 키·shape·dtype·BatchNorm version·적용 후 값이 일치했습니다. 생성 중 관측한 Python 파일/소켓/pretrained 호출 0회·RNG/U 보존은 전체 추론 검증과 별개입니다.
- **연산·영상 검증:** 학습 CPU의 중간·최종 텐서 28개를 원본 계산 reference와 대조했습니다. 이어 합성 CFR/VFR·offset·회전 metadata·AAC 7종의 21프레임에서 전처리·시간 연산·NMS/guide를 대조하고, 복구 검사를 포함해 40회 관측했습니다. 누락/장면 전환 뒤 새 모델과 결과가 같았습니다. 학습 모델이 이 합성 영상에서 채택한 차선은 0개이며, 양성 곡선·guide 분기는 별도 제어 입력의 두 차선으로 검사했습니다.
- **전처리·자원:** 고정 imgaug 0.4.0의 RGB uint8/cubic 경로를 축약해 대조했으며 전체 패키지는 실행하지 않았습니다. 좌표는 resize의 pixel center를 coded extent로 복원하고, 원본 평가기의 `W−1` export와 구분합니다. 유지 이력은 한 프레임의 특징/확률/guide 약 4.12MB입니다. 모델·중간 연산·reference를 포함한 검사 프로세스 peak 약 2.36GB는 단일 관측이며 운영 메모리 상한이 아닙니다.
- **조건:** 코드 라이선스와 가중치/학습 데이터 조건은 별도로 확인해야 합니다. [CULane 조건](https://xingangpan.github.io/projects/CULane.html#license)은 비상업 사용·파생물/재배포를 구분합니다. [VIL-100](https://github.com/yujun0-0/MMA-Net/blob/8f95908e2814baee23c6189996062cf2d87f714a/dataset/README.md)의 CC BY-NC-SA 4.0과 RVLD root Apache-2.0 고지를 동일한 파일별 허가로 취급하지 않습니다. 전체 학습 이력·추가 파일 조건은 미확인입니다.

공식 [UFLDv2 파일](https://drive.google.com/file/d/1oEjJraFr-3lxhX_OXduAGFWalWa6Xh3W/view?usp=sharing), RVLD [가중치 ZIP](https://drive.google.com/file/d/1PjbN2uQ-7DgFJjApH1vRx81vEo_Tvn-9/view?usp=sharing)·[전처리 ZIP](https://drive.google.com/file/d/14JI2BIwJ677_rCBLGQiHvl6IF-n0LIwH/view?usp=sharing)을 사용했습니다. 자체 SHA-256은 변경 탐지용이며 발행자 인증이나 권리 보증이 아닙니다.

| 파일 | 실제 bytes | 로컬 SHA-256 |
| --- | ---: | --- |
| CULane ResNet-18 | 825,264,756 | `956616371ee758551c455d28c1c8a9732b39d7fbd85bc70b9869424a5121f967` |
| RVLD segmentation | 144,073,841 | `c488ecd893d59efc7ae7f0f823c484f6fc0c5a39c33f81e67acc4989066c4ecc` |
| RVLD coefficient | 3,209,961 | `ba0ff33f3d8a11ffcd1bf2cebd38be0582a1f454aa7ac33493572f54a20c2f1c` |
| RVLD temporal | 11,637,793 | `ba84c341be8feffb3275552fb81196807b6db9082d377989743e0137199be5a9` |
| RVLD preprocessed ZIP | 18,362,161 | `fe993a445f074740b75bbdf30463137772dc7881f837411e7b6ca4ac24ca78c1` |
| U.pickle | 40,405 | `911f3206a60548261fc834265fa443d425b6926e1dbba75994bc503015bfc169` |

RVLD 가중치 ZIP은 전체를 저장하지 않고 VIL-100의 세 payload만 선택 확보했습니다.

</details>

## 4. Reproducibility

기준 환경은 Windows · Python 3.13.13 · FFmpeg/ffprobe 9.0.2 Gyan essentials입니다. 기본 CLI에는 GPU/ML 패키지가 필요하지 않습니다.

### Install and clip

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\crd.exe doctor --ffmpeg-dir "D:\tools\ffmpeg\bin"
.\.venv\Scripts\crd.exe clip --input "D:\dashcam\input.mp4" --start 12.35 --end 19.8 --output "D:\review\clip-001" --ffmpeg-dir "D:\tools\ffmpeg\bin"
```

입력 경로는 자신의 파일로 바꾸고 기존 상위 폴더 안의 새 출력 이름을 지정하세요. 도구 위치는 `--ffmpeg-dir` 또는 `CRD_FFMPEG_DIR`로 전달합니다. 새 PC 구성에는 [bootstrap.ps1](scripts/bootstrap.ps1)의 `-DownloadTools`를 사용할 수 있으며 고정 도구 해시를 확인합니다.

검토 렌더링에는 `python -m pip install ".[tracking]"`으로 NumPy/OpenCV를 준비합니다. PyTorch·모델은 기본/선택 패키지 설치에 포함되지 않습니다.

### Road review · CLI & local web

소스 체크아웃에서 개인 비상업 연구용으로 실행합니다. 신뢰하는 로컬 모델 파일과 코드만 사용하세요. [로더](scripts/road_models.py)는 YOLOX Git 버전·상태와 사용할 체크포인트의 SHA-256을 검사합니다. `--research`는 사용 조건을 확인했다는 실행자의 표시입니다.

| `--tools` 루트 아래 경로 (기본 `.tools`) | 준비할 자료 |
| --- | --- |
| `models/yolox` | [YOLOX 고정 커밋](https://github.com/Megvii-BaseDetection/YOLOX/tree/6ddff4824372906469a7fae2dc3206c7aa4bbaee)의 깨끗한 Git 체크아웃 |
| `models/weights/yolox_s.pth` | [YOLOX-s 가중치](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth) |
| `ufld-checkpoints/culane_res18.pth` | [UFLDv2 CULane ResNet-18](https://drive.google.com/file/d/1oEjJraFr-3lxhX_OXduAGFWalWa6Xh3W/view?usp=sharing) · [조건](https://xingangpan.github.io/projects/CULane.html#license) |

```powershell
# 별도 Python 3.13 가상 환경에서 실행
python -m pip install ".[tracking]" pillow loguru psutil tabulate scipy
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m scripts.road_scan --research --progress "D:\dashcam\input.mp4" "D:\review\scan-01"
python -m scripts.road_review --research --progress "D:\dashcam\input.mp4" "D:\review\road-01" --start 0 --end 3
python -m scripts.road_web --research --port 8765
```

**전체 탐색** · `road_scan`은 파일 끝까지 추적을 유지합니다. 결과 폴더의 **`index.html`**을 열면 후보와 점멸 시각을 선택할 수 있습니다. `scan.json`에는 원본 시각과 후보별 근거가 남습니다. 경계 확인 전 4초부터 후 2초까지 추출하고 겹치는 구간은 합칩니다. 후보가 없으면 클립을 만들지 않습니다. 추론은 한 번의 순차 디코딩으로 처리하며 클립 추출과 검증은 원본을 다시 읽습니다.

**구간 검토** · `road_review` 또는 같은 PC의 `http://127.0.0.1:8765`에서 실행합니다. [Windows 시작 파일](scripts/road_web.cmd)로 서버와 브라우저를 함께 열 수 있습니다. 업로드는 한 번에 한 건, 최대 128 MiB입니다. 응답 후 임시 파일을 정리하며 종료는 Ctrl+C입니다. 신뢰하는 로컬 파일만 사용하고 외부에 포트를 공개하지 마세요.

회전 없는 최대 1920×1080 H.264 입력에서 시작 시각부터 최대 120프레임을 분석합니다. 끝을 지정하면 해당 범위 전체가 제한 안에 있어야 합니다. 같은 디코딩 프레임에서 모델용 화면(긴 축 최대 960px)과 원본 색상을 분리합니다. 1080p 120장의 원본 BGR 임시 파일에 최대 약 747MB가 추가로 필요합니다.

초록 상자는 차량, 노란 점은 차선 모델의 출력입니다. **차량별 확대 검토 → 점멸 시각**을 누르면 주황색 원으로 광원 위치를, 청록색 테두리로 램프 후보를 표시합니다. [경계 통과 버튼](scripts/road_cues.py)은 차량 하단 중심이 모델 경계 반대편에 연속 관측된 시점과 그때까지의 점멸을 보여 줍니다. 자차 이동·슬롯 교체·추적 오류가 섞일 수 있습니다.

| `analysis.json` | 읽는 방법 |
| --- | --- |
| `frames[].amber` | 원본 ordinal·PTS에 연결된 차량별 색상 표본. `center`는 원본 차량 상자 내부 비율, 차량·차선 좌표는 상단 32px 표시줄을 붙이기 전 모델 화면 기준 |
| `indicators[]` | 전체 구간의 차량별 후보·보류 사유·제외 수. `pulses.left/right`는 검토 영상 시작 기준 초 단위 유리수 구간 `[시작, 끝)` |
| `rear_lamps[]` | 차량별 램프 쌍 관측 수, 점멸별 위치 대조(`amber_links`), 양쪽 적색 발광의 첫·마지막 관측 시각(`bilateral_red`). `hints[].rear_lamps`는 경계 확인 당시의 근거 |
| `frames[].rear_predictions` | 선택 모델의 원본 상자, 후면 점수, 상자 안의 좌우 상대 좌표 `centers` 또는 보류 사유. `rear_predictor`에 모델 해시와 표시 기준 기록 |
| `frames[].rear_predictions[].temporal` | 현재 점수 충족(`direct`), 과거 근거로 보완(`supported`), 보류(`unknown`). 표시한 위치에는 근거 수와 처음·마지막 원본 PTS, 안정화에 쓴 표본 수를 기록 |
| `hints[].indicator` | 경계 통과 확인 당시의 후보. `rejected_ordinal`은 250ms 이내 복귀한 고립된 차선 급변 표본이며 관측을 보간하지 않음 |

| CLI · 웹 서버 옵션 | 동작 |
| --- | --- |
| `--tracks-only` | 차량 추적과 점멸 분석을 유지하고 차선과 경계 통과는 생략합니다. |
| `--rear-model FILE SHA256` | `road_review`·`road_web` 전용. 차량 선택 후 **단일 프레임**과 **시간축 안정화**를 전환해 보라색 십자를 비교합니다. **시간축 보완 구간 이동**은 과거 근거를 사용한 시점으로 이동합니다. |
| `--association strict` | 기본값. 고유한 1대1 대응만 유지합니다. |
| `--association mutual` | 동수 그룹 전체에서 양방향 1순위가 일치하고 IoU ≥0.5인 경우를 추가합니다. |
| `--association guarded` | 추적 하나와 검출 여럿이 겹칠 때 폭 ≥64px인 유일한 고득점 검출이 IoU도 1위인 경우만 추가합니다. 점수와 IoU 모두 ≥0.7을 요구합니다. |

`mutual`과 `guarded`는 최근 관측 250ms 이내, IoU 차순위와 격차 ≥0.2, 중복 검출 없음이 필요합니다. 추적 폭은 분석 화면 기준입니다.

<details>
<summary>후면 모델 학습과 로컬 검토</summary>

[학습 도구](scripts/train_rear.py)는 사용 권한이 있는 로컬 NPZ 두 개를 받습니다. 그룹 ID가 겹치면 실행을 중단합니다. 같은 주행이나 같은 차량의 시점은 함께 분할하세요. 모델 가중치는 직접 학습합니다.

| 배열 | 형식과 의미 |
| --- | --- |
| `bgr` | uint8 [N,64,96,3] · 반올림한 원본 차량 상자를 OpenCV INTER_AREA로 축소 |
| `rear` | uint8 [N] · 후면 1, 그 외 0 |
| `points` | float32 [N,2,2] · 화면 왼쪽과 오른쪽 순서의 (x/폭, y/높이). 좌상단 기준이며 양쪽을 판독할 수 없으면 네 값 모두 −1 |
| `group` | Unicode [N] · 영상 또는 주행 그룹 ID |

```powershell
$run = python -m scripts.train_rear train.npz dev.npz rear.bin | ConvertFrom-Json
python -m scripts.train_rear train.npz test.npz rear.bin --evaluate-sha256 $run.sha256
python -m scripts.road_web --research --rear-model rear.bin $run.sha256 --open
```

새 파일 이름을 지정하세요. 학습은 시드 42, AdamW 600스텝이며 기본 CPU, 선택 `--device cuda`입니다. 검토 서버는 시작할 때 지정한 파일과 SHA-256만 사용합니다. 업로드 입력은 MP4입니다.

</details>

### Recorded-input workflow

아래는 자동 탐지 명령이 아니라 **기록된 관측 입력**을 처리하는 명령입니다.

```powershell
crd events list --input "D:\dashcam\input.mp4" --inputs "D:\recording\inputs.json" --output "D:\review\catalog-001" --lane-diagnostics --lamp-diagnostics --ffmpeg-dir "D:\tools\ffmpeg\bin"
crd events replay --input "D:\dashcam\input.mp4" --inputs "D:\review\catalog-001\inputs.json" --catalog "D:\review\catalog-001\catalog.json" --candidate-indices 1 0 --output "D:\review\batch-001" --ffmpeg-dir "D:\tools\ffmpeg\bin"
crd events verify --bundle "D:\review\batch-001" --input "D:\dashcam\input.mp4" --ffmpeg-dir "D:\tools\ffmpeg\bin"
crd events verify-list --listing "D:\review\catalog-001" --require-diagnostics lane lamp
crd events evaluate --labels "D:\evaluation\labels.json"
```

`crd`가 PATH에 없으면 `.\.venv\Scripts\crd.exe`를 사용하세요. 단일 후보는 `--candidate-index 0`입니다. 설치 CLI는 성공 0/JSON stdout, 오류 2/JSON stderr, 취소 130을 반환합니다. 기존 `scripts.*` 명령의 오류 1/JSON stdout 계약도 유지합니다.

API 진입점: [탐지 연결](cheating_racer_detect/analysis/bridge.py), [관측 입력](cheating_racer_detect/events/inputs.py), [후보 목록](cheating_racer_detect/events/catalog.py), [차선/램프 진단](cheating_racer_detect/events/diagnostics.py).

### Synthetic demos and diagnostics

다음 scripts.*와 테스트 명령은 소스 체크아웃에서 실행합니다.

```powershell
python -m scripts.demo_batch_replay --output "D:\review\synthetic-batch"
python -m scripts.demo_lane_replay --output "D:\review\synthetic-lanes"
python -m scripts.demo_lamp_replay --output "D:\review\synthetic-lamps"
python -m scripts.benchmark_batch --seconds 60 --window tail --order reverse
python -m scripts.benchmark_scaling --seconds 300 --window tail
python -m unittest discover -s tests
```

데모는 자체 생성 영상과 scripted 차량·차선·ROI·가시성 선언을 사용합니다. 자동 모델 출력이나 실차 정확도 자료가 아닙니다. [batch 비용 진단](scripts/benchmark_batch.py)은 도구별 호출/시간·SHA 논리 읽기량·raw payload·자체 RAM/표본 임시 용량과 기존 reason family를 보고합니다. 원인 미확인을 조명 변화나 가림으로 단정하지 않습니다.

배포 검사는 [check_install.py](scripts/check_install.py)에서 sdist→wheel·파일/RECORD·새 환경·외부 폴더의 CLI·기본 noML/선택 의존성을 대조합니다. 기존 uv·setuptools≥77·FFmpeg와 선택 설치용 offline cache를 사용하며 실제 검증 자원은 종료 시 정리합니다.

## 5. Experimental Validation

### Real driving · KITTI Tracking

Geiger, Lenz & Urtasun의 [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) 학습용 전방 영상 네 구간을 사용했습니다. [AWS Open Data](https://registry.opendata.aws/kitti/) · [CC BY-NC-SA 3.0](https://www.cvlibs.net/datasets/kitti/). 각 구간의 연속 PNG 120장을 10Hz MP4로 재구성했습니다. 이후 원본 시각은 이 MP4의 PTS입니다.

| 시퀀스 · 시작 프레임 | 승용차 정답 | 비교 검출 | 대응 | 같은 ID로 연결된 인접 쌍 |
| --- | ---: | ---: | ---: | ---: |
| 0003 · 0 | 249 | 332 | 225 | 181 / 241 |
| 0011 · 0 | 514 | 749 | 391 | 279 / 495 |
| 0018 · 180 | 581 | 693 | 513 | 418 / 567 |
| 0020 · 120 | 842 | 1,222 | 721 | 439 / 824 |
| **합계** | **2,186** | **2,996** | **1,850** | **1,317 / 2,127** |

정답은 추론 뒤에만 대조했습니다. 원본 높이 25px 이상 Car와 YOLOX-s 승용차 검출(점수 ≥0.10)을 프레임별 IoU ≥0.5에서 최대 개수, 다음으로 최대 IoU 합이 되도록 일대일 대응했습니다. 검출 중 **61.7%**, 정답 중 **84.6%**가 대응했습니다. 연속 정답 쌍에서 같은 추적 ID가 유지된 비율은 **61.9%**입니다. 미검출·미할당도 분모에 포함했습니다. 가림·잘림·DontCare·Van을 공식 평가기와 동일하게 처리하지 않는 자체 진단입니다.

**점멸을 살펴볼 시간은 얼마나 남을까?** 같은 정답 차량이 매 프레임에 있는 구간을 한 프레임씩 옮겨 세었습니다. 2초간 검출이 모두 대응한 구간은 1,013개였지만, 한 ID로 계속 관측된 구간은 519개였습니다.

| 관측 시간 | 정답 연속 구간 | 모든 프레임 검출 대응 | 동일 ID로 연속 관측 | 그중 분석 화면에서 차량 폭이 계속 80px 이상 |
| --- | ---: | ---: | ---: | ---: |
| 1초 · 11장 | 1,655 | 1,294 | 764 | 240 |
| 2초 · 21장 | 1,245 | 1,013 | 519 | 107 |

모든 프레임에서 검출된 2초 구간 중 494개가 추적 단계에서 끊겼습니다. 첫 단절은 모호한 매칭 381개, 연결할 ID가 없고 새 ID 생성 점수 미달 111개, 최소 점수 미달 2개였습니다.

| 2초 연속 관측 · 각 시퀀스 120장 | 전체 구간 | strict | mutual | guarded | 다른 차량으로 연결된 인접 관측 · strict → guarded |
| --- | ---: | ---: | ---: | ---: | ---: |
| 초기 4구간 | 1,245 | 519 | 522 | 596 | 1 → 1 |
| 조건 조정 0001·0005·0009·0010 | 971 | 255 | 255 | 271 | 1 → 1 |
| 조건 고정 후 0004·0007·0016 | 825 | 123 | 123 | 149 | 4 → 4 |

추가 자료는 0005와 0007의 시작 프레임이 120, 나머지는 0입니다. 매번 동일한 검출로 세 방식을 비교했습니다. 마지막 세 구간에서 늘어난 26개는 모두 0007에 집중됐습니다. 한 번이라도 2초간 추적한 차량은 9→10대(대상 27대), 정답과 대응하지 않은 추적 관측은 133→133개였습니다. 전체 환경에서의 개선 효과는 미확인입니다.

겹치는 구간을 포함합니다. 80px은 차량 크기별 표본을 살펴보기 위한 값이며 램프 가시성을 보장하지 않습니다. 차선 모델의 점이 한 개 이상 있었던 프레임은 384/480, 상대 경계 통과 표시는 0건이었습니다. 차량 박스 정답으로 차선 변경이나 신호 정확도를 평가할 수 없습니다.

i5-9400F CPU 2스레드에서 12초당 처리 시간은 150~194초였습니다. 같은 프로세스에서 네 구간을 한 번씩 처리한 값으로 초기 모델 로딩은 제외했습니다. 로컬 CUDA 경로는 메모리 부족으로 이 실험을 완료하지 못했습니다.

후면 후보를 검사하기 위해 11구간에서 높이 25px 이상인 Car 라벨과 추적 관측을 IoU ≥0.5로 일대일 대응했습니다. [관측각 α](https://github.com/pratikac/kitti/blob/master/readme.tracking.txt)를 기준으로 −90°±45°를 후면 범위로 정했습니다. 후면 2,140개 차량·프레임 중 램프 쌍이 잡힌 것은 159개(7.4%)입니다. 앞·옆 범위 1,554개에서는 0개였습니다. 같은 자료에서 가장자리 잘림 조건을 조정한 결과이며 관측각은 램프 정답을 제공하지 않습니다.

### Rear view and lamp localization

KITTI 6개 시퀀스로 학습하고 2개에서 설정을 비교한 뒤 0007·0010·0018에서 평가했습니다. 학습에는 추적 대응 2,097개와 다른 차량의 정답 상자 67개를 사용했고, 이 중 59개에 양쪽 중심을 표시했습니다. 평가 영상의 Car 1,348개 중 추적과 대응한 1,023개를 대상으로 후면 분류와 실제 표시 조건을 구분했습니다.

| 기준 | 후면 789개 중 선택 | 앞·옆 234개 중 오인 |
| --- | ---: | ---: |
| 후면 점수 ≥0.50 | 721 | 73 |
| 후면 점수 ≥0.90 | 646 | 21 |
| 상자·두 점의 배치까지 통과 | 230 | 4 |

위치 평가는 **두 램프 모두** 기준점과의 거리 √((Δx/폭)² + (Δy/높이)²)가 0.10 이하일 때만 성공으로 셉니다. 학습 좌표의 중앙값을 모든 차량에 적용하는 방법과 비교했습니다. 아래는 점수·표시 조건을 적용하기 전의 위치 추정입니다.

| 표본 | 양쪽 판독 가능 | 중앙값 고정 | CNN |
| --- | ---: | ---: | ---: |
| KITTI 추적 대응 · 후면 차량별 최대 면적 | 9/19 | 2/9 | 9/9 |
| 별도 KITTI 시퀀스 · 정답 상자 | 15/23 | 1/15 | 7/15 |
| comma2k19 · 17구간의 추적 ID별 최대 면적 | 24/70 | 4/24 | 10/24 |

comma2k19에서는 10회 이상 관측된 차량 중 최대 면적 시점의 폭이 80px 이상인 표본을 골랐습니다. 표시 조건을 통과한 12개 중 8개가 두 점 모두 일치했고 3개는 오차 초과, 1개는 판독 보류였습니다. 일치한 8개 중 6개에서는 기존 적색 쌍이 관측되지 않았습니다.

램프 기준점은 모델 출력을 보기 전에 작성자가 화면에서 근사 판독했습니다. 공식 위치 라벨이나 독립 검수 결과가 아닙니다. 동일 차량의 반복·추적 ID 단절이 섞여 있으며, 위치 일치만으로 점등이나 신호 사용을 확인할 수 없습니다.

### Temporal stability

같은 ID와 정답 차량이 유지되고 두 방식 모두 표시한 인접 프레임에서, 좌우 정규화 위치 변화 중 큰 값의 평균을 구했습니다. **단일 프레임 → 시간축 안정화** 순서입니다. 표시 수는 차량·프레임 단위입니다.

| KITTI 평가 구간 | 후면 표시 | 전면·측면 오표시 | 공통 인접 쌍 | 평균 위치 변화 |
| --- | ---: | ---: | ---: | ---: |
| 기존 3개 | 230 → 186 / 789 | 4 → 0 / 234 | 143 | 0.0421 → 0.0342 |
| 추가 5개 | 107 → 95 / 649 | 1 → 1 / 386 | 75 | 0.0528 → 0.0475 |

추가 구간은 0000·0002·0006·0008·0015에서 각각 30·60·0·240·240번부터 120장씩 선택했습니다. Car 1,362개 중 1,035개가 추적과 대응했습니다. 차량별로 최대 5시점을 뽑은 65장 중 양쪽 중심을 판독한 49장에서 허용 오차 내 표시는 21→18건이었습니다. 위치 변화가 작아진 대신 표시 범위가 줄어 웹에서는 두 방식을 별도로 제공합니다.

추가 구간에서 과거 근거로 보완한 7건 중 3건이 후면 정답에 대응했고 4건은 차량 정답과 대응하지 않아 확인할 수 없었습니다. 동일 추적 ID가 다른 정답 차량으로 바뀐 인접 사례가 없어 별도 대조 실험을 했습니다. 서로 다른 차량의 모델 출력을 같은 ID와 같은 상자로 강제 연결한 125개 조합에서 잘못된 후면 보완은 외관 검사 전 7건, 적용 후 0건이었습니다. 이 조합은 개발 중 사용했으며 실제 ID 전환율은 측정하지 못했습니다.

### Real driving · comma2k19

[comma.ai의 comma2k19](https://huggingface.co/datasets/commaai/comma2k19) 전방 영상에서 구간마다 120장을 추출해 10 또는 20Hz의 H.264 MP4로 재구성했습니다. 아래 시각은 재구성한 MP4 기준입니다. [데이터 설명과 인용](https://github.com/commaai/comma2k19) · [MIT](https://github.com/commaai/comma2k19/blob/master/LICENSE)

| 개발 장면 | 경계 통과 확인 | 같은 차량의 자동 점멸 시작 시각 (초) |
| --- | --- | --- |
| 검은 승용차의 왼쪽 진입 | 왼쪽 3.50초 | 화면 왼쪽 2회 · 2.10, 2.85 |
| 회색 승용차의 오른쪽 진입 | 오른쪽 8.00초 | 화면 오른쪽 5회 · 4.50, 5.10, 5.80, 6.50, 7.20 |
| 차로 유지·양쪽 빨간 등 점등·나란히 주행·촬영 차량 이동 | 네 구간에서 0건 | 반복 후보 0건 |

오른쪽 사례는 72번 표본의 경계 급변을 제외한 뒤에도 사전 표시한 이동 구간보다 1초 늦게 확인됐습니다. 두 진입 사례는 규칙 조정에 사용했고 비교 장면 일부는 구간이 겹칩니다.

설정을 고정한 뒤 다른 영상에서 같은 시작 위치로 자른 6구간과, 주황색이 반복된 화면을 찾아 고른 10구간을 추가했습니다. 추가 16구간에서 경계 통과 후보는 없었고, 앞차의 빨간 등이 켜진 장면에서 옆 차량의 화면 왼쪽 점멸 6회를 찾았습니다. **경계 통과 없이도 차량별 점멸을 검토할 수 있습니다.**

22구간 2,640프레임에서 추적 ID 507개 중 3개에 반복 후보가 나타났습니다. 같은 검출 결과에서 최소 차량 크기를 80×36px에서 64×30px로 낮춰도 후보는 같았습니다. 48×24px에서는 노란 차체가 있는 차량에 1건이 추가됐지만 원본에서 점멸을 확인하기 어려워 기본 조건을 유지했습니다. ID는 고유 차량 수와 다르며, 선별된 영상에 독립 신호 정답이 없어 정밀도·재현율을 추정할 수 없습니다.

후면 램프 쌍은 29개 ID의 699개 프레임에서 관측됐습니다. 점멸 13회 중 6회가 같은 쪽 램프 위치와 일치했고 7회는 대조할 근거가 부족했습니다. 같은 오른쪽 진입 장면을 앞뒤로 늘린 180프레임 영상에서는 130번 프레임(13초)에 후보를 찾고 9–15초의 60프레임을 저장했습니다.

**후면 점수가 점멸 구간에 미치는 영향** · 단일 프레임 방식은 점멸 구간 66프레임에서 후면 점수로 57장, 화면 경계로 3장, 좌우 배치로 1장을 보류했습니다. 같은 쪽 주황색 중심과 모델 추정점이 정규화 거리 0.10 이내로 두 프레임 이상 겹친 경우를 세었습니다.

| 표시 조건 | 기존 점멸과 위치 일치 · comma2k19 | 전면·측면에 잘못 표시 · KITTI |
| --- | ---: | ---: |
| 단일 프레임 | 2/13 | 4/234 |
| 시간축 안정화 | 3/13 | 0/234 |
| 후면 점수 조건만 제거 | 13/13 | 71/234 |

시간축으로 추가된 1회는 기존 적색 쌍으로도 위치를 확인한 장면입니다. 적색 쌍과 대조할 수 없던 7회 중 모델과 위치가 일치한 것은 두 방식 모두 1회입니다. 점멸 13회는 추적 ID 3개의 반복 관측이며 실제 방향지시등 정답이 없습니다. 두 자료의 분모와 측정 대상이 달라 이 비교로 신호 정확도를 추정할 수 없습니다.

### Controlled tests

| 검증 축 | 확인한 범위 | 남은 범위 |
| --- | --- | --- |
| 시간·미디어 | 자체 CFR/VFR·offset·회전·AAC·긴 GOP·실패/취소/복구·원본 보존 | 실제 블랙박스 장시간/분할 파일 |
| 추적·사건 | 수치 oracle·native OpenCV·관측/예측/모호성·주입 후보·unknown·평가 분모 | 실차 ID/탐지/자동 차선·램프 의미 |
| batch | 7개 미디어 profile의 독립 coded BGR/원본 PTS·역순 결과·저장 재검사·정리 실패와 새 실행 | keyframe seek·실차/HD 처리 성능 |
| 모델 연구 | UFLDv2 학습 CPU/GPU·Frame 연결, RVLD 합성 영상의 학습 CPU/후처리·상태 초기화 | RVLD 전체 imgaug/GPU·실차 정확도·최종 모델 채택 |
| 램프 시간·ROI/입력 | 제어 15조건·1,137표본, 후속 입력의 CFR/VFR·offset·회전 4종·231프레임: 원본 PTS/픽셀·특징/품질/mask·출처 대조 | 자동 ROI·시간 모델의 의미 분류·실차 성능 |
| 패키지 | wheel/sdist 경계·Windows clean 설치·noML/선택 CLI | 다른 OS·공개 패키지 배포 |

RVLD attention은 같은 `1×64×96×160` 입력·7×7 이웃을 사용해 전체 unfold와 8행 타일을 비교했습니다. CPU 2 threads·경로당 새 프로세스 3회·각 warmup 1회/측정 3회 조건입니다.

| Attention 비용 | 전체 unfold | 8행 타일 |
| --- | ---: | ---: |
| 최대 단일 unfold payload | 192.68MB | 16.06MB |
| 프로세스 peak working set 중앙값 | 1.31GB | 0.58GB |
| 측정 호출 시간 중앙값 | 1.90초 | 1.39초 |

위 수치는 격리한 attention 연산의 관측값입니다. 프로세스 peak에는 import·입력이 포함되고, 시간에는 검사 계측이 포함됩니다. 전체 추론·제품의 메모리/속도 개선율은 아닙니다. 타일 1/4/8/16행의 학습 텐서 40개와 합성 7종·21프레임의 baseline/8행 경로 출력은 정확히 같았습니다. 기존 기본 경로는 유지합니다.

램프 실험에서는 실제 점멸 외에 **공통 조명 변화와 정지 이미지의 ROI 흔들림**도 높은 1.5Hz 적합도를 만들었습니다. 균일 2Hz 표본에서는 0.5Hz와 1.5Hz가 같은 적합도를 보였습니다. 국소 대비가 제거한 공통 조명 반례도 있었지만 ROI 흔들림은 남았습니다. 주기만으로 신호를 분류할 수 없으며, 이 점수는 점멸 확률·관측 coverage·실차 정확도가 아닙니다.

후속 품질 연구에서 차량의 평행 이동/축별 scale은 ROI 상대 이동 0으로 유지됐습니다. 실제 픽셀 지지 영역의 기하와 밝기 적합도는 정지면 ROI 흔들림에서 R²=1.000, 밝기 변화를 함께 넣은 조건에서도 R²≈0.987이었습니다. 높은 상관만으로 ROI 오류를 확정하거나 실제 점멸 후보를 제거할 수 없습니다. 가림 양옆을 기하 이력으로 가교하지 않으며, 이웃 ROI의 지지가 부족하면 해당 민감도 질의를 생략합니다.

시계열 창의 최대 120행 payload는 49,680bytes이며 Python metadata·생산자 버퍼·임시 복사·소비자가 보관한 이전 창의 RAM은 별도입니다. 자체 10fps·최소 관측 span 1초 설정은 원본 시각 1초에서 시간/행 조건을 만족했습니다. 이는 가시성·의미 수락이 아니며 미래 프레임을 기다리는 연산은 없습니다. 제어 누락 실험은 제출 11회 중 관측 7·actual/source 부재 각1·실패1·취소1을 각각 기록했습니다. 학습·분류 성능은 미검증입니다.

세 시간 구조는 전결측 입력에서 유한한 결과와 관측 mask를 유지했고, 미래 입력 변경의 prefix 오차는 FP32 허용범위 안이었습니다. 합성 영상 4종·231프레임에서 693회 CPU forward와 원본 PTS/픽셀·입력 불변을 확인했습니다.

공통 램프 평가는 12개 합성 세션의 420개 사례에서 차량·세션별 분리와 누락·보류·실패를 포함한 분모를 검증했습니다. 전체 2초 창에서 TCN의 마지막 15표본은 균일 간격에서 1.4초, 불규칙 간격에서 1.175초를 포함했습니다. 두 모델에 동일한 1초 창을 주는 경로도 원본 표본으로 검증했습니다. 점수 계산은 테스트 대역으로 검산했고, 실제 신호 분류 성능은 학습 모델과 독립 실차 정답이 확보된 뒤 평가합니다.

별도 외관 보조 실험은 기존 IoU 후보 안에서 중심부 BGR 코사인 유사도와 IoU를 비교했습니다. 합성 10장면의 마지막 프레임에서 정답이 있는 검출 19건을 평가했습니다. 올바른 기존 ID 유지가 2→6건으로 늘었고, 색이 뒤바뀐 대조군 때문에 오연결도 2→4건으로 늘었습니다. 같은 색에서는 연결을 보류했습니다. CFR·VFR 재생에서도 같은 결과가 나왔습니다. 학습한 외관 특징과 자동 검출은 실차 검증이 남아 있습니다. [DeepSORT](https://arxiv.org/abs/1703.07402) · [BoT-SORT](https://arxiv.org/abs/2206.14651).

4.4초·44프레임의 합성 영상에서 후보 두 개를 저장하고 원본으로 재검증하는 데 걸린 중앙값은 기록 관측만 사용할 때 4.04초, 같은 작업에서 CPU 모델도 먼저 실행할 때 33.84초였습니다. 조건당 새 프로세스 3회이며 별도 모델 로딩은 제외했습니다. 추가 조건에서 YOLOX-s 13.61초와 UFLDv2 15.15초가 가장 큰 비용이었습니다. 이 영상에서 차량 검출과 유효 차선점은 0건이었고, 저장된 검토 클립에는 두 조건 모두 같은 주입 관측을 사용했습니다.

자체 96×64/10fps의 두 후보를 새 프로세스로 비교한 결과입니다. 5초 head와 60초 tail에서 후보·신호·원본 ordinal/PTS 매핑은 같았습니다.

| 배치 비용 | 이전 | 공유 윈도우 |
| --- | ---: | ---: |
| 원본 raw 픽셀 디코딩 | 2회 | 1회 |
| 생성 raw payload | 1,069,056bytes | 811,008bytes |
| 원본 SHA-256 읽기 | 16회 | 16회 |
| 원본 전체 디코딩 검사 | 2회 | 2회 |
| 파생 전체 디코딩 검사 | 4회 | 4회 |

이는 해당 합성 구간의 중복 픽셀 작업 감소입니다. 전체 wall time의 유의한 개선은 확인하지 않았습니다. 원본 전체 읽기·검사/인코딩은 남아 있고, hash bytes는 물리 디스크 I/O가 아닙니다. 자체 RAM은 FFmpeg 자식/GPU를 제외하며 표본 임시 용량은 순간 최대치를 놓칠 수 있습니다.

![제외 영역별 배경 이동 추정 오차](assets/figures/motion-mask-study.svg)

*Figure 9. 자체 합성 texture pair의 제외 영역 비교. 정답 mask는 자동 인식이 아니며 기존 YOLOX-s는 12회 입력에서 차량 0개를 검출했습니다. 전경 이동을 잘 맞춘 수치도 자차 이동·현재 가시성의 인증이 아닙니다.*

## 6. Limits and Next Steps

| 항목 | 지원 범위 |
| --- | --- |
| 미디어 | 단일 로컬 MP4·H.264 8-bit 4:2:0 SDR 1개·AAC 0~1개 |
| 시간·회전 | 첫 원본 비디오 PTS 기준 `[start,end)`·CFR/VFR·시작 offset·90도 단위 회전 |
| 분석/검토 | 원본 축≤1024·프레임당 탐지≤64·선택 구간≤120프레임·제한된 time base |
| 실도로 검토 | 원본≤1920×1080·분석 축≤960·회전 없음. 구간 검토·웹은 최대 120프레임, 전체 탐색은 파일 단위 CLI |
| 입력 재생 | 한 차량·JSON≤1 MiB·입력/디코딩 구간≤120프레임 |
| batch | 명시 후보 1~120개·직렬 처리·각 창≤120프레임·전체 확정 또는 전체 실패 |
| 시간축·픽셀 | 전체 O(N) 시간축·단일 소유 픽셀 창; 교체 중 기존+신규 두 창의 임시 공간 필요 |
| 평가 | GT/예측 각≤64·명시 대응/시간 정책·unknown/미탐 포함 |
| 복구 | 원본/기존 결과 덮어쓰기 금지·오류/취소 시 소유 자원 정리 |

HEVC·HDR·다중 비디오/자막/데이터 트랙·분할 파일 결합·네트워크/재분석 지점·상위 경로(`..`)는 지원하지 않습니다. 마지막 포함 프레임의 표시 길이는 요청 끝을 넘을 수 있습니다.

현재 입력 주입형 규칙은 자동 차량 자세·자차 이동·차선 가시성/물리 ID·램프 위치/좌우/의미 인식을 대신하지 않습니다. 다음은 모델별 호출 비용과 자원 사용을 줄이는 방안의 검증, 독립 실차 정답 준비입니다. 현재 가시성·점멸 증거를 예측/생성 픽셀로 채우지 않습니다. HD·장시간 처리 성능, 실영상 정밀도/재현율·unknown coverage·연속 파일·사용자 검토 효과와 최종 모델/전체 권리는 미검증입니다. 자동 신고·법적 위반 확정을 제공하지 않으며 프로젝트 라이선스는 미정입니다.

## References

1. Ge et al. (2021). [YOLOX](https://arxiv.org/abs/2107.08430). 탐지 후보.
2. Frossard et al. (2019). [DeepSignals](https://arxiv.org/abs/1905.01333). 공간·시간 신호 추론.
3. Qin et al. (2022). [UFLDv2](https://arxiv.org/abs/2206.07389). hybrid anchor 차선 표현.
4. Jin et al. (2023). [Recursive Video Lane Detection](https://openaccess.thecvf.com/content/ICCV2023/html/Jin_Recursive_Video_Lane_Detection_ICCV_2023_paper.html). 시간 문맥 차선 연구.
5. Zheng et al. (2022). [CLRNet](https://arxiv.org/abs/2203.10350), Honda & Uchida (2024). [CLRerNet](https://arxiv.org/abs/2305.08366). refinement·confidence 대안.
6. Gopalkrishnan et al. (2023). [Vehicle Light Localization](https://arxiv.org/abs/2307.14571v2), Greer et al. (2023). [Patterns of Vehicle Lights](https://arxiv.org/abs/2307.14521). 위치·가시성 표현.
7. Chai et al. (2024). [TLD](https://arxiv.org/abs/2409.02508). 차량 신호 분류 자료.
8. [OpenCV KalmanFilter](https://docs.opencv.org/4.11.0/dd/d6a/classcv_1_1KalmanFilter.html), [FFmpeg](https://ffmpeg.org/ffmpeg.html). 수치·미디어 API.
