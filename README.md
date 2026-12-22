# cheating-racer-detect

**블랙박스에서 차선 변경 후보를 찾고, 같은 차량의 램프가 깜빡인 시점을 확인합니다.**

Windows PC에서 주행 MP4를 분석해 후보별 클립과 원본 시각을 저장하는 연구 도구입니다.

[빠른 시작](#빠른-시작) · [분석 방법](#분석-방법) · [실험 결과](#실험-결과) · [지원 범위](#지원-범위와-한계)

> [실영상 예시](guides/experiments.md#주행-영상의-점멸) · 오른쪽으로 진입한 차량의 6초 클립
>
> **9초** 시작 → **13초** 경계 통과 확인 → **15초** 끝

점멸이 보이지 않아도 미점등으로 판정하지 않습니다. 신호 상태는 `unknown`으로 남고, 방향지시등 사용 여부는 사람이 확인합니다.

## 빠른 시작

| 하려는 일 | 실행 도구 | 결과 |
| --- | --- | --- |
| [시각을 아는 장면 저장](#모델-없이-클립-만들기) | `crd clip` | 원본 구간 클립과 추출 기록 |
| [긴 영상에서 후보 찾기](#영상에서-후보-찾기) | [`road_scan`](scripts/road_scan.py) | 후보 목록과 전후 클립 |
| [차량별 점멸 확인](#차량-한-대를-자세히-보기) | [`road_web`](scripts/road_web.py) · [`road_review`](scripts/road_review.py) | 차량 확대 화면 또는 검토 영상과 프레임별 기록 |

### 모델 없이 클립 만들기

Windows PowerShell에서 저장소 루트를 열고 Python 3.13과 FFmpeg·ffprobe를 준비합니다. 아래 경로를 PC에 맞게 바꾸세요. `D:\review`는 미리 만들고, `clip-01`은 아직 없는 폴더 이름을 사용합니다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
$env:CRD_FFMPEG_DIR = 'D:\tools\ffmpeg\bin'
$crd = '.\.venv\Scripts\crd.exe'
& $crd doctor
& $crd clip --input 'D:\dashcam\input.mp4' --start 12.35 --end 19.8 --output 'D:\review\clip-01'
```

결과 폴더에서 `clip.mp4`와 `result.json`을 확인합니다. 원본 첫 영상 프레임을 0초로 두고 12.35초 이상, 19.8초 미만에 시작한 프레임을 선택합니다. 가변 프레임 레이트(VFR) 영상도 실제 표시 시각을 사용합니다.

### 영상에서 후보 찾기

먼저 [연구 환경과 모델 준비](guides/road-review.md#설치)를 마치세요. 자동 분석에는 PyTorch와 별도 모델 파일이 필요합니다. 아래 예시는 해당 환경에서 실행합니다.

```powershell
python -m scripts.road_scan --research --progress 'D:\dashcam\input.mp4' 'D:\review\scan-01'
```

`scan-01\index.html`에서 후보를 선택하면 확인 시각 **4초 전부터 2초 후까지** 영상 범위 안에서 재생할 수 있습니다. 겹치는 구간은 하나로 합칩니다. 후보가 없으면 `scan.json`과 목록만 남습니다.

### 차량 한 대를 자세히 보기

```powershell
python -m scripts.road_web --research --open
```

브라우저에서 MP4를 선택하고 시작 시각을 입력합니다. **차량별 확대 검토 → 점멸 시각**을 누르면 주황색 원으로 광원 위치를, 청록색 테두리로 램프 후보를 확인할 수 있습니다. [표시 색상과 보류 사유](guides/road-review.md#결과-읽기)

웹 검토에도 [같은 연구 환경](guides/road-review.md#설치)이 필요합니다. 한 번에 한 파일(최대 128 MiB), 한 구간(최대 120프레임)을 처리합니다. 전체 파일을 탐색할 때는 `road_scan`을 사용하세요. 서버는 이 PC에서만 사용하고 `Ctrl+C`로 종료합니다.

## 분석 방법

| 단계 | 방법 | 근거가 부족할 때 |
| --- | --- | --- |
| 시각 복원 | [FFmpeg·ffprobe](cheating_racer_detect/media.py)로 프레임의 표시 시각(PTS)과 시간 단위를 보존 | 원본 시간축을 검증할 수 없으면 처리 중단 |
| 차량 추적 | [YOLOX-s](scripts/road_models.py) 검출과 [OpenCV 칼만 필터](cheating_racer_detect/tracking/motion.py)를 실제 프레임 간격으로 연결 | 기본 설정에서 여러 차량의 연결이 모호하면 이력 종료 |
| 경계 통과 | UFLDv2가 찾은 차선과 [차량 하단 중심의 상대 위치](scripts/road_cues.py)를 비교 | 경계 반대편에서 연속으로 관측되지 않으면 후보 보류 |
| 점멸 관측 | 원본 픽셀에서 [주황색 빛의 반복](scripts/road_signals.py)과 [적색 램프 쌍](scripts/road_lamps.py)을 따로 추적 | 가림이나 조명 급변 등으로 근거가 끊기면 이력 분리 |

**관측과 추정**　구간 검토에 [후면 CNN](scripts/rear_model.py)을 추가하면 램프 중심 추정점을 보라색 십자로 표시합니다. [시간축 안정화](scripts/road_rear_time.py)는 현재 프레임의 두 점을 과거 관측과 비교해 보완합니다. 추정점으로 점멸 기록을 채우지 않습니다.

### 추적 화면 예시

| 차량 관측 | 위치 예측 | 모호한 연결 |
| --- | --- | --- |
| ![합성 영상의 실제 관측](assets/figures/observed.png) | ![검출이 없는 위치 예측](assets/figures/prediction.png) | ![겹치는 연결 후보](assets/figures/ambiguity.png) |

합성 입력을 실제 렌더러로 그린 결과입니다. 예측만 있는 프레임은 램프 관측에 쓰지 않습니다. 추적 ID는 영상 안에서만 쓰는 임시 번호입니다.

<details>
<summary>기록한 관측을 다시 계산하고 클립을 검증하는 방법</summary>

![원본 대조부터 후보 묶음 확정까지](assets/figures/input-replay.svg)

[사건 재생 도구](guides/replay.md)는 원본 MP4와 별도로 기록한 차선·램프 입력을 받습니다. `crd events verify`로 클립과 프레임 시각을 다시 대조할 수 있습니다. 자동 탐색의 `scan.json`은 이 도구의 입력 형식과 다릅니다.

</details>

## 실험 결과

**실영상에서 어디까지 확인했나**　주간 전방 영상에서 차량 후면이 보이는 장면을 중심으로 검토했습니다. 아래 수치는 각각 다른 단계를 측정합니다.

| 검증 질문 | 표본과 관측 결과 |
| --- | --- |
| 같은 차량을 2초간 놓치지 않고 따라갔나? | KITTI 4구간에서 연속으로 등장한 2초 창 1,245개 중 519개에서 동일 ID를 유지했습니다. 겹치는 창도 포함합니다. |
| 시간축 보완으로 램프 위치가 덜 흔들렸나? | 별도 KITTI 5구간의 공통 인접 75쌍에서 평균 위치 변화가 0.0528 → 0.0475로 줄었습니다. 후면 649건 중 위치를 표시한 건수도 107 → 95로 줄었습니다. |
| 실제로 관측한 점멸과 램프 추정점이 겹쳤나? | comma2k19에서 추적 ID 3개의 점멸 13회 중 단일 프레임은 2회, 시간축 보완은 3회 일치했습니다. 추가 1회는 적색 램프 쌍으로도 확인한 사례입니다. |

독립적으로 확인한 방향지시등 사용 정답이 없어 미점등 탐지의 정밀도와 재현율은 미검증 상태입니다. [표본 선정·측정 기준·반례](guides/experiments.md)

<details>
<summary>평가 방법과 오인 사례</summary>

![미검출과 보류를 포함한 평가 예시](assets/figures/assessment-coverage.svg)

설명용 예시입니다. 차선을 바꾼 사건을 놓친 경우와 신호를 확인할 수 없는 경우를 구분합니다.

![제외 영역에 따른 배경 이동 추정 오차](assets/figures/motion-mask-study.svg)

합성 장면에서는 앞차가 화면을 크게 차지하면 배경 대신 앞차의 움직임을 따라갈 수 있습니다. 그림의 정답 마스크는 실험자가 제공했습니다.

</details>

## 지원 범위와 한계

- **입력**　로컬 MP4 한 개, H.264 8-bit 4:2:0 SDR 영상 한 트랙과 선택적 AAC 한 트랙을 지원합니다. HEVC·HDR·다중 영상·분할 파일 결합은 지원하지 않습니다.
- **회전과 크기**　클립 추출은 90도 단위 회전 정보를 처리합니다. 자동 분석은 회전 없는 최대 1920×1080 영상에서 실행합니다.
- **해석**　카메라 차량의 이동도 경계 통과처럼 보일 수 있습니다. 반사광과 제동등은 점멸로 오인할 수 있고, 적색 방향지시등은 놓칠 수 있습니다. 위반 확정이나 자동 신고 기능은 없습니다.
- **연구 범위**　다음 검증 대상은 차량이 서로 겹칠 때 좌우 램프가 실제로 보이는지, 독립 판독한 신호와 관측이 일치하는지입니다.

## 참고 자료

[모델과 실행 환경](guides/road-review.md) · [입력 재생과 검증](guides/replay.md) · [실험 방법과 참고문헌](guides/experiments.md)

<details>
<summary>연구 배경과 초기 구상도</summary>

![차량 탐지와 시공간 신호 연구의 관계](assets/figures/research-context.svg)

YOLOX와 DeepSignals 논문을 참고해 작성한 개념도입니다. 논문에 보고된 성능은 이 프로젝트의 측정값과 구분합니다.

![주행 관측과 램프 시계열의 개념](assets/figures/concept-scene.png)

![초기 라이브러리와 목표 분석 구조](assets/figures/pipeline.png)

두 그림은 초기 설계를 설명하는 AI 생성 자료입니다. 현재 웹 화면과 구현 범위는 위의 실행 방법을 기준으로 확인하세요.

</details>

프로젝트 라이선스는 미정입니다. 연구용 모델·가중치·데이터에는 각각의 사용 조건이 적용됩니다. [모델별 출처와 조건](guides/road-review.md#모델-파일)
