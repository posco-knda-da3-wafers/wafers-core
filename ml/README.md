# 이온밀 냉각계통 조기경보 ML (`ml/`)

반도체 이온밀 식각장비 냉각계통(`pressure_low` + `leak`) 고장을 **3시간(P1) · 12시간(P2) 전**에 조기경보하고 원인을 진단하는 ML 패키지입니다.

## 설치 (3단계)

1. **패키지 설치**: 저장소 루트에서 `pip install -r requirements.txt`
2. **모델 및 원천 데이터 준비** (`outputs/`, `ml/data/`는 `.gitignore` 대상):
   - GitHub Release `model-cooling_3h12h_v1.0` 의 `cooling_3h12h_v1.0.tar.gz` → `bundle/` 내용을 `outputs/models/` 로
   - GitHub Release `mlops-data-v1` 의 장비 parquet 20개 + `faults.parquet` + `manifest.json` (약 1.6GB) → `ml/data/interim/` (학습·평가·DB CSV 재생성 시 필요 → 약 1분 소요)
   ```powershell
   # gh CLI 로그인 필요 (gh auth login)
   gh release download model-cooling_3h12h_v1.0 --pattern cooling_3h12h_v1.0.tar.gz --dir outputs/release_dist
   tar -xzf outputs/release_dist/cooling_3h12h_v1.0.tar.gz -C outputs/releases
   Copy-Item -Recurse outputs/releases/cooling_3h12h_v1.0/bundle outputs/models
   gh release download mlops-data-v1 --dir ml/data/interim
   ```
3. **환경변수 (선택)**: 기본 경로(`outputs/models`, `outputs/models/preprocessors`) 외 다른 폴더를 쓸 때만 지정합니다.
   ```powershell
   $env:WAFERS_MODELS_DIR = "/path/to/models"
   $env:WAFERS_PREPROCESSORS_DIR = "/path/to/models/preprocessors"
   ```

## 실행 순서 (`ml/scripts/`)

저장소 루트(`wafers-core/`)에서 번호 순서대로 실행합니다. 각 스크립트 상단 주석과 `--help`에서 자세한 입력·출력 설명을 확인할 수 있고, 생성되는 모든 폴더·파일·컬럼 설명은 **[outputs/README.md](../outputs/README.md)**에 정리돼 있습니다.

| 번호 | 스크립트 | 하는 일 | 입력 → 출력 |
|---:|---|---|---|
| 01 | `01_train.py` | 18모델 학습·임계값 보정, 전처리기 및 폴드 캐시 저장 | `ml/data/interim/` (또는 폴드 캐시) → `outputs/models/`, `outputs/fold_cache/` |
| 02 | `02_evaluate.py` | 70~100% 테스트 성능·95% CI 평가 | `outputs/models/` + `outputs/fold_cache/` (없으면 `ml/data/interim/`에서 자동 산출·캐시) → 콘솔 표 / 선택 JSON |
| 03 | `03_predict.py` | 배치 추론·경보 발령·TreeSHAP 원인진단 | `outputs/models/` + `outputs/fold_cache/` 또는 원천 1대 → `predictions.parquet`, `alarms.csv`, `alarm_causes.json` |
| 04 | `04_export_for_db.py` | 테스트 구간 DB 백필용 CSV 4종 생성 | `outputs/models/` + `outputs/fold_cache/` (없으면 `ml/data/interim/`에서 자동 산출·캐시) → `outputs/db_export/*.csv` |

### 경량 MLOps 실행 스크립트 (`ml/scripts/`)

재생 재학습 사이클 → 릴리스 → DB 적재 흐름입니다. 레지스트리는 PostgreSQL(`models`·`model_deployments`·`model_events`)이며 MLflow 는 쓰지 않습니다. 자세한 정책·실측은 **[ml/mlops/README.md](mlops/README.md)** 를 참고하세요.

| 구분 | 스크립트 | 하는 일 |
|---|---|---|
| 사이클 | `run_cycles.py` | 기준 릴리스에서 T 마다 재학습 → 그림자 평가 → 게이트 판정 → `outputs/releases/<버전>` 생성 |
| 릴리스 | `package_release.py` | 모델 폴더 + DB CSV 로 릴리스 폴더 직접 만들기 (기준 버전용) |
| 적재 | `publish_release.py` | 로컬 compose 적재 또는 GitHub Release 업로드 + EC2 Load model 실행 |

아래는 팀원 1사이클 데모(로컬 파일 레지스트리)이며 배포·DB 경로에서는 쓰지 않습니다.

| 번호/구분 | 스크립트 | 하는 일 |
|---|---|---|
| 05 | `05_monitor_drift.py` | 운영 구간 센서 PSI·주간 FA·입력 품질 드리프트 감시 |
| 06 | `06_retrain_and_gate.py` | 확장 재학습 → 동결 → 섀도 평가 → 4대 승격 게이트 판정·롤백 훈련 |
| 07 | `07_shadow_eval.py` | 동결 후보 모델 무발송 섀도 평가 및 승격 게이트 검증 |
| 데모 | `run_rolling_demo.py` | 70~80% 누적 운영 → 80~100% 미래 평가 전체 분기 시뮬레이션 실행 |
| 복구 | `rollback.py` | 직전 활성 버전 1명령 롤백 및 SHA-256 무결성 확인 |
| 검증 | `verify_run.py` | 학습·보정 없이 저장된 실증 산출물·해시체인 독립 재검증 |

```powershell
# 01~04 전체 순서 실행 (이미 outputs/models/에 모델 묶음을 두었으면 01은 생략 가능)
python ml/scripts/01_train.py
python ml/scripts/02_evaluate.py --with-ci
python ml/scripts/03_predict.py --fold-cache-dir outputs/fold_cache --out-dir outputs/inference_run
python ml/scripts/04_export_for_db.py --out-dir outputs/db_export

# (대안) 캐시 없이 장비 1대만 빠르게 추론 테스트할 때
python ml/scripts/03_predict.py --raw-tool-parquet ml/data/interim/01M02.parquet --tool-id 01M02 `
  --faults-parquet ml/data/interim/faults.parquet --out-dir outputs/inference_01M02
```

## 모델 요약

- **입력 피처**: 총 **18피처** (고장 이력 8 + 10분 센서·PM 카운터 10, 폴드별 3개 전처리기 필수)
- **모델 구조**: **LightGBM · XGBoost · CatBoost** × **3폴드** 무가중 로짓 가중 앙상블 (총 18개 네이티브 모델)
- **임계값·성능** (평가 구간 70~100%, 전체 20대 통합 기준):
  - **기본 3h·12h (`FA 2.0/주`)**: `P1 0.081336` / `P2 0.127950` · 관측 재현율 **73.1% (`125/171`)**, 정밀도 **29.2% (`165/565`)**, **F2 0.562**, 주간 오경보 **1.68/주**, 선행 중앙 **5.65h**

## 로깅 및 단위 테스트

- **표준 `logging` 설정 (`ml/mlops/logging_config.py`)**:
  - `ml/mlops/`·`ml/scripts/` 전체가 Python 표준 `logging`을 사용하며, 레벨 우선순위는 `CLI --log-level > WAFERS_LOG_LEVEL > LOG_LEVEL > INFO`입니다(`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`).
  - 진단 로그는 `stderr`로만 출력하고(`propagate=False`) CLI의 JSON 결과(`stdout`)와 분리해 파이프라인 출력을 보호합니다.
- **오프라인 `pytest` 스위트 (`ml/tests/`, 총 175건)**:
  - `ml/tests/test_logging_config.py` (71건): 로그 레벨 필터링, 환경변수/CLI 우선순위, `stderr`/`stdout` JSON 분리 및 루트 핸들러 중복 방지 회귀 검증
  - `ml/tests/test_ml_core_unit.py` (45건): 18피처·3h/12h 설정, 경보 상태머신(2연속·12h 쿨다운·P1 승격·시간 공백 `hold`·배치/증분 일치), 사건 평가·F2, 승격 게이트, 입력 품질 검증
  - 기존 MLOps 테스트 59건 (`test_mlops_smoke.py`, `test_mlops_cycles.py`, `test_retrain_next.py`)

```powershell
# 로그 레벨 지정 실행 예시
python ml/scripts/02_evaluate.py --log-level DEBUG
$env:LOG_LEVEL = "WARNING"; python ml/scripts/verify_run.py --help

# ML·MLOps 전체 단위 테스트 실행 (완전 오프라인)
python -m pytest ml/tests -q
```

## 라이브러리 모듈 (`ml/scripts/`)

실행 스크립트와 실시간 API가 `import`해 쓰는 공용 모듈입니다.

| 파일 | 역할 |
|---|---|
| `config.py` | 기본 경로·환경변수, 18피처 순서, 6개 설비 부위 매핑, 임계값 상수 |
| `data.py` | 4초 원천 로드, 고장 병합·초발 태깅, 10분 격자, 72h purge 분할 |
| `features.py` | 18피처 산출 및 폴드별 계층 강건 정규화·PM 기준선 JSON 직렬화 |
| `model.py` | 무가중 3-GBDT 학습, 네이티브 저장·로드(XGB 트리 범위 강제), 앙상블 추론 |
| `alarm.py` | P1/P2 운영 상태머신(`fresh` + 2연속 + 12h 쿨다운 + 승격) 및 고압 R2/R4 규칙 |
| `explain.py` | 앙상블 근사 TreeSHAP 계산 및 6개 설비 부위·`alarm_causes` 변환 |
| `evaluate.py` | 사건 4분류, 정밀도·재현율·F2·FA/wk, 장비 클러스터 95% CI 계산 |
| `streaming.py` | 10분 단위 증분 추론·멱등성·24h 워밍업 차단·전역 `alarm_id` 스트리밍 워커 |

## 상세 문서

- [경량 MLOps Level-1 안내](mlops/README.md)
- [최종 모델 검토 보고서](docs/model_review_report.md)
- [모델 아키텍처 다이어그램](docs/model_architecture.md)
- [DB 연동 스키마·산출물 명세](docs/db_handoff_model.md)
