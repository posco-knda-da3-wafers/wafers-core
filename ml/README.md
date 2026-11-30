# Wafer Etcher Cooling-Loss Prediction ML (`ml/`)

PHM 2018 반도체 식각장비 냉각 손실(`pressure_low` + `leak`) 조기 예지 및 원인 진단 최종 모델(`Final_D0_unweighted`)의 프로덕션·DB 연동용 모듈입니다.

- **최종 모델 사양**: `D0` **18피처 전용** (고장 이력 8 + 10분 센서/PM 10, 4초 HF·잔차 완전 제외) + **불균형 처리 `none`**(학습·ES 검증 모두 `sample_weight=1` 무가중) + **3-GBDT(LGB/XGB/CatBoost) × 3-Fold 로짓 가중 앙상블** (총 18개 네이티브 모델).
- **운영 규칙**: `fresh(<=30분)` + `2연속 디바운스(간격 <=15분)` + `12h active/쿨다운` + `P2 쿨다운 중 P1 긴급 승격` (`P1 >= 0.180233`, `P2 >= 0.273669`, Stage 2 비활성, 고압 `R2/R4` 별도 규칙).
- **확정 테스트 성능 (70~100%, 20대 / `03M02` 제외 19대)**:
  - 전체 20대 `P1 OR P2`: 관측 재현율 **70.3%** (`123/175`, 보수적 64.4%) · 정밀도(출동적중률) **44.3%** (`191/431`) · F2 **0.629** · FA/wk **1.07**
  - 19대(`03M02` 제외): 관측 재현율 **59.7%** (`74/124`, 보수적 53.2%) · 정밀도 **37.7%** (`121/321`) · F2 **0.534** · FA/wk **0.95**

---

## 디렉터리 구조

```text
ml/
├── README.md
├── scripts/                 # 평면 모듈 + 얇은 CLI (같은 폴더 기준 import)
│   ├── config.py            # 경로, D0 18피처 순서, 6개 설비 부위 매핑, 임계값/운영점 프리셋
│   ├── data.py              # 4초 원천 로드, 고장 병합(1h/20m)·초발 태깅, 10분 격자, 72h purge 분할
│   ├── features.py          # D0 18피처 전용 산출 + FeaturePreprocessor(JSON 저장/로드)
│   ├── model.py             # 무가중 3-GBDT 학습, 네이티브 저장/로드(XGB iteration_range 강제), 앙상블 추론
│   ├── alarm.py             # AlarmState(JSON 직렬화), P1/P2 상태머신(step/batch), FA 보정기, R2/R4 규칙
│   ├── explain.py           # 근사 앙상블 TreeSHAP, 6부위 분해, DB alarm_causes 변환
│   ├── evaluate.py          # 사건 4분류, F1/F2/비용절감률, 장비 클러스터 95% CI (모듈 겸 CLI)
│   ├── streaming.py         # 장비별 10분 체크포인트 증분 워커 API (DB 연동 대비)
│   ├── train.py             # 얇은 학습·보정 CLI
│   ├── predict.py           # 얇은 배치 추론·경보·SHAP CLI
│   └── export_for_db.py     # 70~100% 테스트 구간 DB 적재용 CSV 4종 출력 CLI
└── docs/                    # 최종 모델 검토 보고서, 아키텍처 다이어그램, DB 연동 명세서
```

> 데이터(`ml/data/`)와 모델/출력물(`outputs/`)은 `.gitignore` 대상이며 저장소에 커밋하지 않습니다.

---

## 모델 설치

사전 학습된 최종 모델 번들(`wafers_model_v1.zip`, 버전 `d0_unweighted_v1.0`)은 대용량 바이너리 관리 정책상 Git에 포함하지 않고 **팀 공유 구글 드라이브**에서 배포합니다.

### 1) 다운로드 및 압축 해제
1. 팀 구글 드라이브에서 `wafers_model_v1.zip`을 다운로드합니다.
2. 저장소 루트(`wafers-core/`) 기준 **`outputs/models/`** 디렉터리에 압축을 해제합니다 (`outputs/`는 `.gitignore` 대상이므로 커밋되지 않습니다).

```powershell
# PowerShell (저장소 루트에서 실행)
Expand-Archive -Path wafers_model_v1.zip -DestinationPath outputs/models -Force
```

```bash
# Bash / macOS / Linux (저장소 루트에서 실행)
unzip -o wafers_model_v1.zip -d outputs/models
```

압축 해제 후 아래와 같은 구조가 되면 설치가 완료됩니다.

```text
outputs/models/
├── VERSION.txt                                       # 모델 버전, config_fingerprint, 생성일, SHA-256 목록
├── final_ensemble_manifest.json                      # 18피처 순서, 가중치, 임계값, 18개 모델 파일 목록
├── feature_subsystem_mapping_18.csv                  # 18피처 -> 6개 설비 부위·권장 조치 매핑
├── p1_6h_{lgb,xgb,cat}_fold{1,2,3}.{txt,json,cbm}    # P1(6h) 9개 네이티브 모델
├── p2_24h_{lgb,xgb,cat}_fold{1,2,3}.{txt,json,cbm}   # P2(24h) 9개 네이티브 모델
└── preprocessors/
    ├── preprocessor_fold1_ref0.400.json              # Fold 1 계층 정규화 + PM 기준선
    ├── preprocessor_fold2_ref0.475.json              # Fold 2 계층 정규화 + PM 기준선
    └── preprocessor_fold3_ref0.550.json              # Fold 3 계층 정규화 + PM 기준선
```

### 2) 기본 경로 및 환경변수 설정
별도 설정 없이 `outputs/models/`에 압축을 해제하면 모든 CLI(`predict.py`, `evaluate.py`, `export_for_db.py`)와 `D0EnsembleModel.load()`가 기본 경로를 자동으로 사용합니다. 다른 경로에 모델을 배치할 경우 환경변수 또는 CLI 인자(`--models-dir`, `--preprocessors-dir`)로 지정할 수 있습니다.

| 항목 | 환경변수 | 기본값 | 설명 |
|---|---|---|---|
| 모델 번들 디렉터리 | `WAFERS_MODELS_DIR` | `<repo>/outputs/models` | 18개 네이티브 모델 및 `final_ensemble_manifest.json` 위치 |
| 폴드 전처리기 디렉터리 | `WAFERS_PREPROCESSORS_DIR` | `<WAFERS_MODELS_DIR>/preprocessors` | 폴드별 3개 전처리기 JSON 위치 (`predict.py`는 미지정 시 `<models-dir>/preprocessors` 자동 탐색) |
| 원천 데이터 디렉터리 | `PHM_RAW_DIR` | `<repo>/ml/data/raw/phm_data_challenge_2018` | PHM 2018 원천 CSV 위치 |

```powershell
# PowerShell 환경변수 재정의 예시
$env:WAFERS_MODELS_DIR = "/path/to/wafers_models"
$env:WAFERS_PREPROCESSORS_DIR = "/path/to/wafers_models/preprocessors"
```

```bash
# Bash 환경변수 재정의 예시
export WAFERS_MODELS_DIR="/path/to/wafers_models"
export WAFERS_PREPROCESSORS_DIR="/path/to/wafers_models/preprocessors"
```

---

## CLI 사용법

저장소 루트(`wafers-core/`)에서 실행합니다.

### 1) 학습 및 임계값 보정 (`train.py`)
```bash
# 원천 interim parquet에서 전처리기 JSON + D0 18피처 + 18모델 일괄 학습
python ml/scripts/train.py \
  --interim-dir ml/data/interim \
  --out-dir outputs/models \
  --evaluate

# 사전 계산된 폴드 피처 캐시(ref_{0.400,0.475,0.550}.parquet) 재사용 시 (~45초)
python ml/scripts/train.py \
  --fold-cache-dir outputs/fold_cache \
  --manifest-path ml/data/interim/manifest.json \
  --out-dir outputs/models \
  --evaluate
```

### 2) 배치 추론·경보·원인진단 (`predict.py`)
> **폴드 전처리 규칙**: 3-Fold 확장창 모델이므로 반드시 폴드별 3개 전처리기(`0.40`, `0.475`, `0.55`) 또는 3개 폴드 피처 파일이 필요하며, 단일 전처리기 복제 fallback은 금지됩니다.

```bash
# 원천 4초 parquet + 폴드별 3개 전처리기 JSON 디렉터리
python ml/scripts/predict.py \
  --models-dir outputs/models \
  --raw-tool-parquet ml/data/interim/01M02.parquet \
  --tool-id 01M02 \
  --faults-parquet ml/data/interim/faults.parquet \
  --preprocessors-dir outputs/models/preprocessors \
  --preset FA_1.5 \
  --out-dir outputs/inference_01M02

# 사전 계산된 폴드별 3개 피처 parquet 디렉터리
python ml/scripts/predict.py \
  --models-dir outputs/models \
  --fold-cache-dir outputs/fold_cache \
  --out-dir outputs/inference_all
```

### 3) 테스트 평가 (`evaluate.py`)
```bash
python ml/scripts/evaluate.py \
  --models-dir outputs/models \
  --fold-cache-dir outputs/fold_cache \
  --manifest-path ml/data/interim/manifest.json \
  --with-ci
```

### 4) DB 적재용 70~100% 테스트 CSV 출력 (`export_for_db.py`)
```bash
python ml/scripts/export_for_db.py \
  --models-dir outputs/models \
  --fold-cache-dir outputs/fold_cache \
  --manifest-path ml/data/interim/manifest.json \
  --out-dir outputs/db_export
```
`predictions.csv`, `alarms.csv`(오경보 포함 전 발령 + `parent_alarm_id`), `alarm_causes.csv`(전 경보 × 18피처 TreeSHAP), `alarm_state_final.csv`(20대 최종 상태) 4종을 생성합니다.

---

## 10분 스트리밍 워커 API (DB 연동)

`ml/docs/db_handoff_model.md` 스키마(`predictions`, `alarms`, `alarm_causes`, `alarm_state`)에 맞춘 실시간 워커 호출 예시입니다.

```python
import sys
sys.path.insert(0, "ml/scripts")

from config import FINAL_MODELS_DIR, PREPROCESSORS_DIR
from features import FeaturePreprocessor
from model import D0EnsembleModel
from streaming import StreamingWorker

# 기본 경로(outputs/models) 또는 WAFERS_MODELS_DIR / WAFERS_PREPROCESSORS_DIR 환경변수 자동 사용
ens = D0EnsembleModel.load(FINAL_MODELS_DIR)
preps = [
    FeaturePreprocessor.load_json(PREPROCESSORS_DIR / "preprocessor_fold1_ref0.400.json"),
    FeaturePreprocessor.load_json(PREPROCESSORS_DIR / "preprocessor_fold2_ref0.475.json"),
    FeaturePreprocessor.load_json(PREPROCESSORS_DIR / "preprocessor_fold3_ref0.550.json"),
]
# alarm_id_generator에는 DB `SELECT nextval('alarms_alarm_id_seq')` 등 전역 양의 정수 시퀀스 주입 권장
worker = StreamingWorker(ensemble=ens, preprocessors=preps, model_version="d0_unweighted_v1.0")

# 재시작 복원 시 최근 24h 원천 텔레메트리(warmup_raw_df)와 조회 시작 시각(warmup_window_start_ts)으로 복원 필수
# (24h 이력 미복원 시 `warmup_ready=False`로 발령 자동 차단, `require_warmup=True`로 즉시 예외 강제 가능)
# worker.load_state(saved_stream_state, warmup_raw_df=last_24h_raw_df, warmup_window_start_ts=t_last - 86400, require_warmup=True)

# 10분 주기 체크포인트마다 새 4초 청크 + 신규 병합 고장 전달
# (t <= last_checkpoint_ts 중복/역순 입력은 상태 변경 없이 skipped=True로 멱등 처리)
payload = worker.process_checkpoint(
    tool_id="01M02",
    checkpoint_time=t_cp,
    raw_chunk_df=chunk_df,
    new_fault_events=new_faults,
)
# DB 적재 대상:
#   payload["prediction"]   -> predictions 테이블
#   payload["alarm"]        -> alarms 테이블 (전역 고유 bigint alarm_id + parent_alarm_id)
#   payload["alarm_causes"] -> alarm_causes 테이블 (6개 설비 부위 SHAP 분해)
#   payload["alarm_state"]  -> alarm_state 테이블 (JSON 직렬화 상태)
#   payload["stream_state"] -> 워커 영속 상태 (재시작 시 worker.load_state(...)로 복구)
```

---

## 관련 문서

- [최종 모델 검토 보고서](docs/model_review_report.md)
- [모델 아키텍처 다이어그램](docs/model_architecture.md)
- [DB 연동 스키마·산출물 명세](docs/db_handoff_model.md)
