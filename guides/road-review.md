# 차량별 검토와 모델 설정

[처음으로](../README.md) · [재현과 검증](replay.md) · [실험 결과](experiments.md)

긴 영상에서 후보를 찾을 때는 **전체 탐색**, 차량의 점멸을 자세히 볼 때는 **구간 검토**를 사용합니다. 경계 통과 후보가 없어도 구간 검토에서 같은 차량의 점멸을 살펴볼 수 있습니다.

[설치](#설치) · [모델 파일](#모델-파일) · [실행](#실행) · [결과 읽기](#결과-읽기) · [후면 모델 학습](#후면-모델-학습)

## 설치

Windows와 Python 3.13, Git, FFmpeg·ffprobe가 필요합니다. 기준 환경은 Python 3.13.13과 FFmpeg 9.0.2 Gyan essentials입니다. [도구 설치 스크립트](../scripts/bootstrap.ps1)의 `-DownloadTools` 옵션으로 지정 빌드를 내려받아 해시를 확인할 수도 있습니다.

저장소 루트의 PowerShell에서 아래처럼 CPU용 환경을 만듭니다. FFmpeg가 PATH에 있거나 프로젝트의 기본 도구 폴더에 설치돼 있다면 `CRD_FFMPEG_DIR` 설정은 생략합니다. 패키지 설치만으로는 연구용 스크립트와 모델이 설치되지 않습니다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:CRD_FFMPEG_DIR = 'D:\tools\ffmpeg\bin'
python -m pip install ".[tracking]" pillow loguru psutil tabulate scipy
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
crd doctor
```

가상 환경 활성화를 사용할 수 없으면 `python`과 `crd`를 각각 `.\.venv\Scripts\python.exe`와 `.\.venv\Scripts\crd.exe`로 바꿔 실행합니다.

## 모델 파일

소스 체크아웃에서 개인 비상업 연구용으로 실행합니다. 신뢰하는 로컬 모델 파일과 코드만 사용하세요. [로더](../scripts/road_models.py)는 YOLOX Git 버전·상태와 사용할 체크포인트의 SHA-256을 검사합니다. `--research`는 사용 조건을 확인했다는 실행자의 표시입니다.

| `--tools` 루트 아래 경로 (기본 `.tools`) | 준비할 자료 |
| --- | --- |
| `models/yolox` | [YOLOX 고정 커밋](https://github.com/Megvii-BaseDetection/YOLOX/tree/6ddff4824372906469a7fae2dc3206c7aa4bbaee)의 깨끗한 Git 체크아웃 |
| `models/weights/yolox_s.pth` | [YOLOX-s 가중치](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth) |
| `ufld-checkpoints/culane_res18.pth` | [UFLDv2 CULane ResNet-18](https://drive.google.com/file/d/1oEjJraFr-3lxhX_OXduAGFWalWa6Xh3W/view?usp=sharing) · [조건](https://xingangpan.github.io/projects/CULane.html#license) |

`--tracks-only`로 구간만 검토하면 차선 파일을 생략할 수 있습니다. 후면 CNN은 선택 사항이며 아래 학습 절차로 별도 준비합니다. [그 밖의 연구 모델과 가중치 기록](experiments.md#모델-비교)

## 실행

`D:\dashcam\input.mp4`를 실제 영상 경로로 바꾸고 `D:\review`를 먼저 만드세요. 출력 폴더 이름은 실행할 때마다 새로 지정합니다. 아래 명령은 각각 독립적으로 사용할 수 있습니다.

### 전체 탐색

```powershell
python -m scripts.road_scan --research --progress "D:\dashcam\input.mp4" "D:\review\scan-01"
```

`road_scan`은 파일 끝까지 추적을 유지합니다. 결과 폴더의 **`index.html`**을 열면 후보와 점멸 시각을 선택할 수 있습니다. `scan.json`에는 원본 시각과 후보별 근거가 남습니다. 경계 확인 전 4초부터 후 2초까지 추출하고 겹치는 구간은 합칩니다. 후보가 없으면 클립을 만들지 않습니다. 추론은 한 번의 순차 디코딩으로 처리하며 클립 추출과 검증은 원본을 다시 읽습니다.

예를 들어 첫 번째 클립은 `crossing-0001/clip.mp4`입니다. 폴더 안의 `index.html`과 클립의 상대 경로를 유지하세요. 원본 0초 또는 파일 끝에 걸리면 그 범위까지만 저장합니다. 후보가 겹치면 하나의 클립을 여러 후보가 공유할 수 있습니다.

### 구간 검토

```powershell
python -m scripts.road_review --research --progress "D:\dashcam\input.mp4" "D:\review\road-01" --start 0
python -m scripts.road_web --research --port 8765 --open
```

첫 명령은 지정한 시각부터 최대 120프레임을 처리해 `original/clip.mp4`, `review.mp4`, `analysis.json`을 만듭니다. `--end 3`처럼 끝을 지정하면 선택한 범위가 120프레임 이내여야 합니다. 30fps에서 120프레임은 약 4초입니다.

두 번째 명령은 같은 PC의 `http://127.0.0.1:8765`에서 웹 검토 화면을 엽니다. [Windows 시작 파일](../scripts/road_web.cmd)로 서버와 브라우저를 함께 열 수 있습니다. 업로드는 한 번에 한 건, 최대 128 MiB입니다. 응답 후 임시 파일을 정리하며 종료는 Ctrl+C입니다. 신뢰하는 로컬 파일만 사용하고 외부에 포트를 공개하지 마세요.

회전 없는 최대 1920×1080 H.264 영상만 처리합니다. 모델 입력은 긴 축을 960px 이하로 줄이며 색은 원본에서 읽습니다. 1080p 120장의 원본 BGR 임시 파일에 최대 약 747MB가 추가로 필요합니다.

## 결과 읽기

초록 상자는 차량, 노란 점은 차선 모델의 출력입니다. **차량별 확대 검토 → 점멸 시각**을 누르면 주황색 원으로 광원 위치를, 청록색 테두리로 램프 후보를 표시합니다. [경계 통과 버튼](../scripts/road_cues.py)은 차량 하단 중심이 모델 경계 반대편에 연속 관측된 시점과 그때까지의 점멸을 보여 줍니다. 자차 이동·슬롯 교체·추적 오류가 섞일 수 있습니다.

**후면 모델을 켠 경우**　차량을 고르고 **단일 프레임**과 **시간축 안정화**를 전환합니다. 현재 프레임의 후면 점수가 낮아 과거 표본을 참조한 구간이 있으면 **시간축 보완 구간 이동** 버튼이 나타납니다. 보라색 십자는 모델의 위치 추정입니다. 색상으로 직접 관측한 점멸과 따로 비교하세요.

**점멸 시각이 없는 경우**　`no_repeat`는 같은 위치에서 주황색 점멸이 반복되는 것을 확인하지 못했다는 뜻입니다. `light_change`는 차량 전체 밝기의 급변, `mixed_sides`는 양쪽 점멸 시각의 불일치를 나타냅니다. 세 경우 모두 실제 방향지시등 사용 여부를 확정할 수 없습니다.

| `analysis.json` | 읽는 방법 |
| --- | --- |
| `frames[].amber` | 원본 ordinal·PTS에 연결된 차량별 색상 표본. `center`는 원본 차량 상자 내부 비율, 차량·차선 좌표는 상단 32px 표시줄을 붙이기 전 모델 화면 기준 |
| `indicators[]` | 전체 구간의 차량별 후보·보류 사유·제외 수. `pulses.left/right`는 검토 영상 시작 기준 초 단위 유리수 구간 `[시작, 끝)` |
| `rear_lamps[]` | 차량별 램프 쌍 관측 수, 점멸별 위치 대조(`amber_links`), 양쪽 적색 발광의 첫·마지막 관측 시각(`bilateral_red`). `hints[].rear_lamps`는 경계 확인 당시의 근거 |
| `frames[].rear_predictions` | 선택 모델의 원본 상자, 후면 점수, 상자 안의 좌우 상대 좌표 `centers` 또는 보류 사유. `rear_predictor`에 모델 해시와 표시 기준 기록 |
| `frames[].rear_predictions[].temporal` | 현재 점수 충족(`direct`), 과거 근거로 보완(`supported`), 보류(`unknown`). 표시한 위치에는 근거 수와 처음·마지막 원본 PTS, 안정화에 쓴 표본 수를 기록 |
| `hints[].indicator` | 경계 통과 확인 당시의 후보. `rejected_ordinal`은 250ms 이내 복귀한 고립된 차선 급변 표본이며 관측을 보간하지 않음 |

## 옵션과 추적 방식

| CLI · 웹 서버 옵션 | 동작 |
| --- | --- |
| `--tracks-only` | `road_review`·`road_web` 전용. 차량 추적과 점멸 분석을 유지하고 차선과 경계 통과는 생략합니다. |
| `--rear-model FILE SHA256` | `road_review`·`road_web` 전용. 차량 선택 후 **단일 프레임**과 **시간축 안정화**를 전환해 보라색 십자를 비교합니다. **시간축 보완 구간 이동**은 과거 근거를 사용한 시점으로 이동합니다. |
| `--association strict` | 기본값. 고유한 1대1 대응만 유지합니다. |
| `--association mutual` | 동수 그룹 전체에서 양방향 1순위가 일치하고 IoU ≥0.5인 경우를 추가합니다. |
| `--association guarded` | 추적 하나와 검출 여럿이 겹칠 때 폭 ≥64px인 유일한 고득점 검출이 IoU도 1위인 경우만 추가합니다. 점수와 IoU 모두 ≥0.7을 요구합니다. |

`mutual`과 `guarded`는 최근 관측 250ms 이내, IoU 차순위와 격차 ≥0.2, 중복 검출 없음이 필요합니다. 추적 폭은 분석 화면 기준입니다.

## 관측 기준

**자동 관측** · [점멸 분석기](../scripts/road_signals.py)는 실제 검출된 차량 상자를 원본 해상도로 되돌려 좌우의 주황색 연결 성분을 찾습니다. 별도 램프 좌표 입력은 필요 없습니다. 다음 값은 실험용 조건입니다.

| 단계 | 후보가 되기 위한 조건 |
| --- | --- |
| 위치 | 차량 폭 ≥80px, 높이 ≥36px. 상자 높이의 20–75%에서 비슷한 상대 위치에 빛이 반복됨 |
| 시간 | 앞뒤 관측이 있는 발광이 각각 2표본 이상·0.10–0.65초. 시작 간격 0.45–1.10초로 2회 이상 반복 |
| 연속성 | 같은 추적 ID, 연속 프레임, 표본 간격 ≤150ms. 밝기 급변·광원 경합·다른 차량과의 광원 중첩에서 이력 분리 |
| 경계 통과 | 확인 시점까지 최근 4초 안의 연속 구간만 사용. 마지막 점멸 종료 후 1초 이내 |

좌우는 **화면 기준**입니다. 양쪽이 함께 점멸하면 별도로 표시하고, 양쪽의 반복 시각이 다르면 판정을 보류합니다. 적색 방향지시등은 놓칠 수 있고 반사광과 제동등도 오인할 수 있습니다. 실제 신호 상태 `signal`은 `unknown`으로 유지합니다.

**후면 램프 후보** · [위치 분석기](../scripts/road_lamps.py)는 차량 상자 너비의 43–91%만큼 떨어진 적색 영역 두 개가 3프레임 이상, 0.1초 이상 안정적으로 보일 때 좌우 위치를 기록합니다. 상자 좌우 끝에 잘리거나 다른 차량과 겹친 영역은 제외합니다. 점멸 중 같은 쪽 램프 근처에서 2개 이상 표본이 일치했는지 표시합니다. 양쪽 적색이 동시에 밝은 구간과 중앙 상단 발광도 별도로 기록합니다. 위치를 확인하기 어려워도 원래 점멸 후보는 남깁니다.

## 후면 모델 학습

[학습 도구](../scripts/train_rear.py)는 사용 권한이 있는 로컬 NPZ 두 개를 받습니다. 그룹 ID가 겹치면 실행을 중단합니다. 같은 주행이나 같은 차량의 시점은 함께 분할하세요. 모델 가중치는 직접 학습합니다.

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

## 후면 점수와 시간축 보완

**학습 기반 위치 추정** · 승용차 영역을 96×64로 축소합니다. [소형 CNN](../scripts/rear_model.py)의 한 분기는 밝기 대비와 상대적인 적색 성분으로 후면 점수를 계산합니다. 다른 분기는 원본과 좌우 반전 영상에 같은 필터를 적용하고, 24×16 히트맵의 최댓값을 좌우 중심으로 복원합니다. 두 분기는 서로 다른 라벨로 학습합니다.

[단일 프레임](../scripts/road_rear.py)은 원본 상자 80×36px 이상, 화면 경계와 떨어진 관측, 후면 점수 ≥0.90, 좌우 간격 ≥폭의 30%, 높이 차 ≤높이의 15%에서 표시합니다. 점수는 보정된 확률이 아닙니다.

**[시간축 안정화](../scripts/road_rear_time.py)** · 같은 승용차의 원본 PTS를 따라 과거 관측만 참고합니다. 현재 프레임에 두 위치가 있어야 하며, 추정점은 색상 관측·점멸 이력·차선 후보에 사용하지 않습니다.

1. 현재 점수가 0.20 이상 0.90 미만이면 최근 4초 안에서 점수 ≥0.90인 관측 두 장 이상이 적어도 0.10초 간격으로 있어야 합니다. 각 관측의 외관과 두 위치가 현재와 가까워야 합니다. 보완한 결과는 다음 후면 판단의 근거가 될 수 없습니다.
2. 최근 0.20초 안에 0.10초 이상에 걸쳐 유사한 위치가 3장 이상이면 좌표별 중앙값과 현재 위치를 절반씩 반영합니다. 차량 중앙부의 12×8 색상 표본은 이력 비교에만 쓰고 분석 JSON에는 저장하지 않습니다.
3. 관측 누락, 0.15초를 초과한 간격, 다른 차량이 추정점을 덮는 경우, 외관·상자·두 위치의 급변에서 이력을 끊습니다. 외관 비교는 8비트 BGR 표본의 평균 절대 차이 ≤32와 상관계수 ≥0.50을 요구합니다. 실제 차량의 각도나 신원을 확정하지 않습니다.

[처음으로](../README.md) · [재현과 검증](replay.md) · [실험 결과](experiments.md)
