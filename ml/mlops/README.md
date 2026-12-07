# 경량 MLOps Level-1 (교육용 프로토타입)

단일 CPU 서버(Docker) · 외부 유료 도구 무의존. 최종 모델 (18피처)의 운영 관리 절차를 검증합니다.

## 한눈에 보기 (초보자용)
- **모델 본체**: 학습 파일 18개(약 1.4MB)와 설정을 디스크에 두고 SHA-256으로 변경 여부를 검사합니다.
- **관리 정보**: 버전·활성 상태는 JSON, 감사 이력은 JSONL에 저장합니다. `FileStorageAdapter`가 현재 구현입니다.
- **향후 DB**: `db/sql/models.sql`처럼 설정·임계값·활성 상태를 PostgreSQL에 연결합니다. 모델 바이너리를 DB에 넣지 않습니다.
- **구현 경계**: DB 어댑터는 기존 명세의 매핑 틀입니다. 현재 `models` 테이블용 변환·실쓰기·상시 추론 워커는 별도 확장입니다.
- **조회 API**: `GET /api/v1/ops/kpi`는 운영 지표, `GET /api/v1/models`는 검증된 버전 목록을 반환합니다.
- **제어 API**: `POST /api/v1/models/{version}/activate`는 게이트 통과 후보 전환 또는 직전 버전 롤백을 수행합니다.

## 3개 명령으로 점검하기 (저장소 루트, Python 3.12)
```powershell
pip install -r requirements.txt pytest
python -B -m pytest -q ml/tests/test_mlops_smoke.py api/tests/test_mlops_api.py
python -B ml/scripts/run_mlops_bridge.py --source-state "<검증된 상태 원본>" --dashboard-workspace "<dashboard/team-workspace>" --server-python "<FastAPI·uvicorn·pwdlib 설치 Python>" --smoke
```
마지막 명령은 원본을 별도 실행 폴더에 복사한 뒤 HTTP 전환·롤백을 검증합니다. 원본에는 쓰지 않습니다.
시연은 사전 녹화 영상으로만 제공합니다. 기존 동결 모델을 재학습하거나 덮어쓰는 명령이 아닙니다.

## 폴더와 실행 파일
| 위치 | 역할 |
|---|---|
| `ml/mlops/` | 입력 검사·파일 저장소·레지스트리·감시·보정·게이트·격리 파이프라인 |
| `ml/mlops/runtime/` | 폴드별 전처리·예측·경보 상태머신 |
| `ml/scripts/05_monitor_drift.py` | 센서 PSI·주간 오경보·입력 품질 감시 |
| `ml/scripts/06_retrain_and_gate.py`, `07_shadow_eval.py` | 후보 재학습·미발송 비교 평가·승격 판정 |
| `ml/scripts/run_rolling_demo.py`, `verify_run.py`, `rollback.py` | 운영 재생·저장 결과 재검증·직전 버전 복구 |
| `ml/scripts/run_mlops_bridge.py` | 파일 상태 사본으로 API·인증 대시보드 연결 점검 |
| `api/app/routers/mlops.py`, `api/app/mlops_demo.py` | HTTP 3종 및 DB 없이 확인하는 실행 앱 |

## API가 상태 폴더를 찾는 방법
- `MLOPS_STATE_DIR`: 읽기·쓰기 가능한 **상태 사본** 경로. `registry/state.json`이 있어야 합니다.
- `MLOPS_FROZEN_STATE_DIR`: 보호할 원본 경로. 쓰기 대상과 겹치면 `409 frozen_state_read_only`입니다.
- `MLOPS_PACKAGE_DIR`: 선택 설치 시 `mlops/`를 포함한 상위 폴더. 기본값은 저장소의 `ml/`입니다.
- `MLOPS_CONTROL_ENABLED`: 기본은 쓰기 차단입니다. Core에서 `1` 또는 `true`로 명시해야 전환·롤백을 허용합니다.
- `MLOPS_CONTROL_TOKEN`: 설정하면 Core가 `X-MLOps-Token`을 검증합니다. 인증 중계에도 같은 값을 서버 환경변수로 설정하며 브라우저에는 노출하지 않습니다.
- 인증 중계는 로그인 세션의 `X-Workflow-Token`과 같은 출처 Origin/Referer를 추가 검사합니다. 조회 2종은 제어 활성화와 무관합니다.
- `./api`만 담은 Docker 이미지에 런타임이 없으면 기존 API는 시작하고 MLOps 3종만 `503 mlops_runtime_unavailable`을 반환합니다.
- 같은 프로세스의 전환은 잠금으로 직렬화하고, 레지스트리는 OS 파일 잠금·예상 활성 버전·SHA·감사체인도 검사합니다.
- 화면이 보낸 '통과' 표시로 승격하지 않습니다. 저장된 성적에서 4대 게이트를 다시 검증합니다.
- 직전 버전 롤백은 이력과 파일 무결성을 검사한 뒤 파일 포인터를 복구합니다. 추론 워커 교체는 별도입니다.

## 운영 검토 주기
| 단계 | 시점 | 원칙 |
|---|---|---|
| 임계값·정규화 검토 | 2주 ~ 1개월 | 임계값 보정과 정규화 변경 후보 검증을 구분 |
| 정기 재학습 검토 | 분기(1~3개월) | 정답 확정 및 72시간 경계 제외 확인 후 후보 생성 |
| 조건부 검토 | 3주 연속 오경보 초과·PSI > 0.25·주요 정비/부품/레시피 변경 | 자동 반영하지 않고 동일 게이트 적용 |
PSI는 분포 변화 지표이며 정확도 저하의 직접 증명은 아닙니다. 입력 검사 실패 시 `hold`로 보류합니다.
기록 공백은 보간하지 않으며, 배경은 상위 공정 대기 또는 장비 내부 PM 구간 추정입니다.

## 승격 게이트: 4개 모두 통과해야 전환
1. 통합 주간 오경보 ≤ 1.5/주: 20대와 `03M02` 제외 19대 모두 만족.
2. 20대 사건 재현율·F2가 기존 활성 모델보다 낮아지지 않음.
3. 19대 사건 재현율·F2가 기존 활성 모델보다 낮아지지 않음.
4. 입력·확률·결정성·경보 상태머신·학습/미래 구간 격리 검사 통과.

## 서로 다른 두 평가 범위
- **고정 오프라인 기준(70~100%)**: 재현율 70.3% · F2 0.629 · 주간 오경보 1.07/주.
- **운영 재생**: 70~80% 누적 운영 후 80~100% 미래 구간 평가. 위 기준을 대체하지 않습니다.

| 버전 | 20대 재현율 / F2 / FA(주) | 19대 재현율 / F2 / FA(주) | 판정 |
|---|---:|---:|---|
| `v1.0` | 63.5% / 0.575 / 0.906 | 55.7% / 0.512 / 0.820 | 기준 유지 |
| `v1.0-recal` | 63.5% / 0.575 / 0.906 | 55.7% / 0.512 / 0.820 | 임계값 이동 0·동등, 전환 후 SHA 롤백 검증 |
| `v1.1` | 53.1% / 0.514 / 0.554 | 43.0% / 0.428 / 0.452 | 성적 하락으로 승격 거절 |

## 선택: MLflow 비교 화면
로컬 파일 레지스트리를 읽기 전용으로 참조해 별도 SQLite/아티팩트 폴더에 복사합니다. API 이미지의 필수 의존성이 아닙니다.
```powershell
pip install -r ml/mlops/requirements-mlflow.txt
python -B ml/scripts/sync_mlflow.py --state-dir "<검증된 상태 원본>" --mlflow-dir outputs/mlflow --serve
```
브라우저 `http://127.0.0.1:5000`에서 성적·설정·게이트를 비교합니다. MLflow 별칭 변경은 원본 활성 버전을 바꾸지 않습니다.

## 검증 범위
- MLOps 스모크 27건: `ml/tests/test_mlops_smoke.py`.
- HTTP 통합 20건: `api/tests/test_mlops_api.py`; 선택 MLflow 1건: `ml/tests/test_mlflow_sync.py`.
- 레지스트리 전환·거절·롤백·결정성·상태머신과 원본 SHA 보존을 확인합니다.
