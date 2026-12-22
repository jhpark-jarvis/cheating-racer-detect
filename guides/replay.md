# 기록된 관측의 재생과 검증

[처음으로](../README.md) · [차량별 검토](road-review.md) · [실험 결과](experiments.md)

`crd events`는 원본 영상과 별도로 준비한 `inputs.json`으로 사건 후보를 다시 계산합니다. 자동 탐색의 `scan.json`이나 차량별 검토의 `analysis.json`을 직접 넣을 수 없습니다.

## 합성 영상으로 시작하기

저장소 루트에서 Python 3.13 환경을 활성화하고 `python -m pip install ".[tracking]"`을 실행합니다. `crd doctor`로 FFmpeg를 확인한 뒤 아래 데모 중 하나를 선택합니다. 기존 상위 폴더에 새 출력 이름을 지정합니다.

```powershell
python -m scripts.demo_batch_replay --output "D:\review\synthetic-batch"
python -m scripts.demo_lane_replay --output "D:\review\synthetic-lanes"
python -m scripts.demo_lamp_replay --output "D:\review\synthetic-lamps"
```

데모는 직접 만든 영상과 미리 지정한 차량·차선·램프 관측을 사용합니다. 실제 차량 탐지 성능은 [실영상 평가](experiments.md)를 참조하세요.

## 관측 목록과 후보 묶음

아래 예시는 후보가 두 개 이상인 목록에서 1번과 0번을 순서대로 저장합니다. 각 단계의 원본과 입력 파일은 같은 영상을 가리켜야 합니다. `evaluate`는 별도로 작성한 정답·예측 입력을 받습니다.

```powershell
crd events list --input "D:\dashcam\input.mp4" --inputs "D:\recording\inputs.json" --output "D:\review\catalog-001" --lane-diagnostics --lamp-diagnostics --ffmpeg-dir "D:\tools\ffmpeg\bin"
crd events replay --input "D:\dashcam\input.mp4" --inputs "D:\review\catalog-001\inputs.json" --catalog "D:\review\catalog-001\catalog.json" --candidate-indices 1 0 --output "D:\review\batch-001" --ffmpeg-dir "D:\tools\ffmpeg\bin"
crd events verify --bundle "D:\review\batch-001" --input "D:\dashcam\input.mp4" --ffmpeg-dir "D:\tools\ffmpeg\bin"
crd events verify-list --listing "D:\review\catalog-001" --require-diagnostics lane lamp
crd events evaluate --labels "D:\evaluation\labels.json"
```

`crd`가 PATH에 없으면 `.\.venv\Scripts\crd.exe`를 사용하세요. 단일 후보는 `--candidate-index 0`입니다. 설치 CLI는 성공 0/JSON stdout, 오류 2/JSON stderr, 취소 130을 반환합니다. 기존 `scripts.*` 명령의 오류 1/JSON stdout 계약도 유지합니다.

관련 코드　[탐지 연결](../cheating_racer_detect/analysis/bridge.py), [관측 입력](../cheating_racer_detect/events/inputs.py), [후보 목록](../cheating_racer_detect/events/catalog.py), [차선/램프 진단](../cheating_racer_detect/events/diagnostics.py).

## 원본 시간과 좌표

정수 PTS와 time base를 유지하고 첫 영상 프레임을 기준으로 각 시각을 계산합니다.

```math
t_i=(PTS_i-PTS_0)\,time\_base,\qquad \Delta t_i=t_i-t_{i-1}
```

CFR/VFR·시작 offset·90도 단위 회전 metadata를 구분합니다. 분석은 coded raster를 사용하며 실제 전처리에서 적용한 회전만 좌표에 한 번 역변환합니다. 모델용 resize는 원본 픽셀의 관측 해상도를 늘리지 않습니다.

전체 시간축은 순차 검사하고 일반 경로에서 PTS/duration을 16바이트 레코드로 보관합니다. 조회·구간 선택은 immutable timeline과 이진 탐색을 사용합니다. 전체 보관량은 O(N)이며 프로세스 전체의 일정 RAM을 보장하지 않습니다. [미디어 구현](../cheating_racer_detect/media.py)

## 추적과 관측의 경계

운동 상태는 영상면의 `cx/cy/log(width)/log(height)`와 초당 속도입니다. 실제 Fraction dt의 전이·과정 잡음을 OpenCV KalmanFilter에 전달합니다. 기본 추적기는 IoU 후보 그래프의 **고유 1:1 연결**을 수락하고, 모호한 component의 이력을 종료합니다.

관측·예측·모호성을 분리하며 prediction-only를 램프/차선의 실제 차량 관측으로 사용하지 않습니다. 원본/시간/기하 변경·프레임 누락·오류/취소에서는 해당 이력을 폐기합니다. 임계치는 호출자가 명시하는 실험 정책이며 실차로 교정된 기본값이 아닙니다. [Tracker](../cheating_racer_detect/tracking/tracker.py), [motion](../cheating_racer_detect/tracking/motion.py)

차선 decoder는 같은 Frame의 UFLDv2 네 head·lane slot·존재 mask를 보존합니다. 차량 하단 y의 단면은 보이는 인접 anchor 구간 안에서만 보간합니다. 기록 입력에서 현재 구간 가시성·물리 경계 ID·자차 안정/도로 맥락·후면 자세는 외부 선언이며 자동 인식되지 않습니다. 시간 문맥으로 보완한 곡선을 현재 가시성으로 승격하지 않습니다. [decoder](../cheating_racer_detect/analysis/lanes.py), [LaneSectionBridge](../cheating_racer_detect/events/sections.py)

**기록 입력** · [LampObservation](../cheating_racer_detect/events/lamp_observations.py)과 [LampEngine](../cheating_racer_detect/events/lamp.py)은 명시된 좌우 영역·가시성·신호 의미와 원본 밝기·PTS를 검사합니다. 자동 후보를 이 경로의 근거로 주입하지 않습니다. `no_blink_observed`는 지정된 관측창에서 점멸을 확인하지 못했다는 뜻입니다.

## 원본 재검증

입력 v1/v2/v3는 원본 해시·Frame·정책·명시 차선/램프 출처를 기록합니다. 재생은 원본 픽셀과 시각을 다시 대조하고 새 엔진으로 후보·램프 이력을 계산합니다. v2의 차선 출처와 v3의 램프 출처를 legacy의 미기록 상태와 구분하며, canonical 입력·목록/후보 해시를 보존합니다.

일괄 내보내기는 다음 순서로 처리합니다.

1. 관측 입력을 한 번 재생하고 명시한 후보 번호를 검증합니다.
2. 내부적으로 시간순 구간을 계획하고, 중첩·인접 구간을 최대 120프레임으로 묶습니다.
3. 배치 소유 readonly 픽셀 창을 재사용합니다. 기존 분석 창이 더 유리하면 큰 병합 창으로 교체하지 않습니다.
4. 사용자 선택 순서의 결과를 구성하고, 공유 자원 정리 후 전체 batch를 확정합니다.

후보 경로·`candidate_indices`·출력 목록은 사용자가 지정한 순서를 유지합니다. 원본 SHA/전체 디코딩과 각 파생 결과의 독립 검사는 생략하지 않습니다. 오류·취소·정리 실패 시 일부 후보만 성공으로 게시하지 않습니다. [배치 구현](../cheating_racer_detect/events/replay.py), [픽셀 창](../cheating_racer_detect/pixels.py)

후보마다 `candidate.json`, 원본 클립, 무음 coded-view `review.mp4`, 프레임별 원본↔검토 시각 매핑을 제공합니다. 원본 클립의 음성·회전과 검토 MP4의 관측 표시를 구분합니다. 후보 목록은 모든 후보·예정 맥락과 선택적 차선/램프 진단을 제공하며, 입력 사유는 실제 가시성/관측 coverage의 인증이 아닙니다.

[`verify_batch`](../cheating_racer_detect/events/verify.py)는 고정 상대 참조·JSON/미디어 해시·실제 PTS/마지막 duration·회전·AAC 시각을 읽기 전용으로 재검사합니다. 선택한 원본을 제공하면 새 원본 재생 결과도 대조합니다. 목록 검증은 offline 일관성 확인과 원본 재생 검증을 구분합니다. [목록/진단 검사](../cheating_racer_detect/events/listing.py)

## 평가 분모

사건은 방향·시간 bracket과 명시한 일대일 대응 정책으로 평가합니다. 신호 confusion/unknown과 미탐을 포함한 coverage를 보고하며, 보류·미검출을 분모에서 빼지 않습니다. 학습/교정/평가는 주행 세션·차량 단위 분리를 고려해야 합니다. 실영상 GT와 제품 수락 수치는 미정입니다. [평가 구현](../cheating_racer_detect/events/evaluate.py)

## 크기와 입력 제한

| 항목 | 지원 범위 |
| --- | --- |
| 미디어 | 단일 로컬 MP4·H.264 8-bit 4:2:0 SDR 1개·AAC 0~1개 |
| 시간·회전 | 첫 원본 비디오 PTS 기준 `[start,end)`·CFR/VFR·시작 offset·90도 단위 회전 |
| 라이브러리 분석/검토 | 원본 축≤1024·프레임당 탐지≤64·선택 구간≤120프레임·제한된 time base |
| 실도로 검토 | 원본≤1920×1080·분석 축≤960·회전 없음. 구간 검토·웹은 최대 120프레임, 전체 탐색은 파일 단위 CLI |
| 입력 재생 | 한 차량·JSON≤1 MiB·입력/디코딩 구간≤120프레임 |
| batch | 명시 후보 1~120개·직렬 처리·각 창≤120프레임·전체 확정 또는 전체 실패 |
| 시간축·픽셀 | 전체 O(N) 시간축·단일 소유 픽셀 창. 교체 중 기존+신규 두 창의 임시 공간 필요 |
| 평가 | GT/예측 각≤64·명시 대응/시간 정책·unknown/미탐 포함 |
| 복구 | 원본/기존 결과 덮어쓰기 금지·오류/취소 시 소유 자원 정리 |

HEVC·HDR·다중 비디오/자막/데이터 트랙·분할 파일 결합·네트워크/재분석 지점·상위 경로(`..`)는 지원하지 않습니다. 마지막 포함 프레임의 표시 길이는 요청 끝을 넘을 수 있습니다.

## 성능 진단과 회귀 검사

```powershell
python -m scripts.benchmark_batch --seconds 60 --window tail --order reverse
python -m scripts.benchmark_scaling --seconds 300 --window tail
python -m unittest discover -s tests
```

[batch 비용 진단](../scripts/benchmark_batch.py)은 도구별 호출/시간·SHA 논리 읽기량·raw payload·자체 RAM/표본 임시 용량과 기존 reason family를 보고합니다. 원인 미확인을 조명 변화나 가림으로 단정하지 않습니다.

배포 검사는 [check_install.py](../scripts/check_install.py)에서 sdist→wheel·파일/RECORD·새 환경·외부 폴더의 CLI·기본 noML/선택 의존성을 대조합니다. 기존 uv·setuptools≥77·FFmpeg와 선택 설치용 offline cache를 사용하며 실제 검증 자원은 종료 시 정리합니다.

[처음으로](../README.md) · [차량별 검토](road-review.md) · [실험 결과](experiments.md)
