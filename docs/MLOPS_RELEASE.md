# 모델 버전 릴리스 형식

모델 한 버전을 EC2 DB 에 올리는 단위다. 로컬에서 만들고(`ml/mlops/release.py`), EC2 api 컨테이너의 적재기(`api/app/jobs/load_release.py`)가 검증·적재한다.

```
outputs/releases/<버전>/
  release.json      버전 메타데이터 (아래 표)
  SHA256SUMS        자기 자신을 뺀 모든 파일의 "sha256  상대경로" (한 줄에 하나, / 구분)
  bundle/           모델 파일 + preprocessors/ + final_ensemble_manifest.json (+ feature_subsystem_mapping_18.csv)
  data/
    predictions.csv     04_export_for_db.py 출력 (model_version 컬럼은 있어도 되고 없어도 됨)
    alarms.csv
    alarm_causes.csv
    alarm_state.csv     (04_export_for_db.py 의 alarm_state_final.csv)
```

폴더 이름은 `model_version` 과 같아야 한다. 버전 이름은 `[A-Za-z0-9._-]{1,64}`.

## release.json

| 키 | 형식 | 설명 |
|---|---|---|
| `schema_version` | int | 현재 `1` |
| `model_version` | str | 버전 이름 (models PK) |
| `status` | str | `candidate` · `active` · `archived` · `rejected` · `approved`. `active` 로 올리면 기존 active 는 `archived` |
| `cycle` | int \| null | 재학습 사이클 번호 (기준 버전 0) |
| `parent_version` | str \| null | 비교 대상(직전 챔피언). **먼저 등록돼 있어야 한다** |
| `available_from_frac` | float | 학습 컷 T (장비별 시간축 비율 0~1). 이 시각 이후 예측만 저장 |
| `eval_window` | [from, to] \| null | 판정에 쓴 평가 구간 (비율) |
| `metrics` | object | 20·19대 recall·f2·fa·precision·event_count 등 |
| `gate` | object \| null | 판정 결과. `{"verdict": "promote" \| "hold", ...}` (ml/mlops/gate.py 결과) |
| `trigger` | object \| null | 재학습 사유 (drift, 주간 FA 연속 초과, 주기 등) |
| `deployments` | list | 설비별 활성 시작 `{tool_id, from_sec, reason}` — 비어 있으면 등록만 하고 화면에는 안 나감 |
| `artifact_sha256` | str | `bundle/` 트리 해시 (ml/mlops/storage.py 와 같은 규칙). 버전 불변성 검사에 쓴다 |
| `release_tag` | str | GitHub Release 태그 `model-<버전>` |
| `note`, `created_at` | str | 참고용 |

## 적재기가 지키는 규칙

- **무결성**: SHA256SUMS 와 파일이 하나라도 다르거나, 목록에 없는 파일·빠진 파일·`..` 경로가 있으면 거부.
- **불변성**: 같은 버전에 다른 `artifact_sha256` 이 오면 거부 (`--force` 로만 교체). 새 모델이면 버전 이름을 새로 붙인다.
- **멱등성**: 같은 릴리스를 다시 적재하면 그 버전 행을 지우고 다시 넣는다. 결과 행 수 동일.
- **원자성**: 한 트랜잭션 + advisory lock. 실패하면 DB 는 적재 전 그대로.
- **경보 번호 재매핑**: CSV 의 `alarm_id` 는 버전 안에서만 유일 → 전역 id 로 바꾸고 `parent_alarm_id`·`alarm_causes`·`alarm_state` 도 함께 변환. 그래서 **재적재하면 경보 id 가 바뀐다.**
- **정비 기록 재연결**: 재적재 시 그 버전 경보에 달린 정비 기록은 (설비, 발령 시각, 등급, 도메인)이 같은 새 경보로 다시 연결.
- **교대 기록**: `deployments` 를 `model_deployments` 에 끼워 넣는다. 덮고 있던 구간은 그 시각에서 잘리고, 그 뒤 기존 교대는 유지. 그 버전 예측이 없는 시각부터는 활성화할 수 없다. 같은 설비 구간 겹침은 DB 제약(EXCLUDE)이 막는다.
- **버전 일치**: CSV 의 `model_version` 값이 릴리스 버전과 다르면 거부.

## 재학습 사이클로 후보 릴리스 만들기 (`ml/scripts/run_cycles.py`)

기준 릴리스(이미 DB 에 있는 버전)를 챔피언으로 두고 데이터 유입을 재생한다. 경계는 `ml/mlops/cycles.py` 의 `CYCLE_BOUNDARIES`.

```bash
python ml/scripts/run_cycles.py --base-release outputs/releases/d0_unweighted_v1.0                      # 기본 .70/.80/.90/1.0
python ml/scripts/run_cycles.py --base-release outputs/releases/d0_unweighted_v1.0 --boundaries 0.70,0.80,1.0   # 1사이클
```

| 경계 | 하는 일 |
|---|---|
| T=.80 | [.70,.80) 운영 감시(사유 기록) → .80 이전만으로 v1.1 학습(폴드 끝 .60/.675/.75, 보정 [.75,.80)) |
| [.80,.90) | 챔피언 vs v1.1 그림자 평가 (.90 까지만 읽음, 끝 직전 max(예측 구간,48h) 제외) |
| T=.90 | 판정: 승격이면 v1.1 `status=active` + 설비별 .90 부터 `deployments`, 아니면 `rejected`. 같은 방식으로 v1.2 학습 |
| 1.0 | v1.2 판정: 이후 운영 구간이 없어 `approved`/`rejected` 기록만 (화면에서 수동 전환은 가능) |

- 오경보 예산(FA/주)은 **기준 번들의 보정 목표**를 그대로 쓴다(`thr_p2_cal_1p5_fa_wk` → 1.5, 키가 없으면 2.0). 후보 임계값 보정과 게이트 상한에 같은 값이 쓰여, 챔피언과 같은 운영점에서 비교된다. `--fa-cap` 으로 바꿀 수 있다.
- 게이트: FA ≤ 예산(20·19대), 재현율·F2 비퇴행(20·19대, 둘 중 하나라도 떨어지면 hold), 무결성, **평가 고장 30건 미만이면 hold**. 사유는 `gate.reason`.
- 무결성에 포함: 입력 품질, 확률 유한, 결정성, 상태기계 일치, 학습 경계 감사, 판정 단계 읽기 범위, **챔피언 평가 예측 = DB 예측**.
- DB 적재 CSV(T~100%)는 판정을 `cycle<k>/verdict.json` 으로 남긴 뒤에만 계산하고, `04_export_for_db.export_frames_for_db` 결과가 파이프라인 예측과 같은지 대조한다.
- 중간 산출물: `outputs/mlops_runs/<기준>_<경계>_fa<예산>/` (`plan.json`, `cycle<k>/{candidate,export,training_audit.json,verdict.json,done.json}`, `summary.json`). 같은 폴더로 다시 실행하면 끝난 사이클은 건너뛴다.
- 버전 이름은 기준의 `vX.Y` 를 사이클마다 하나씩 올린다(`d0_unweighted_v1.0` → `v1.1`, `v1.2`). 부모는 재학습 시점의 챔피언.

## 만들기 · 적재하기

```bash
# 로컬: 모델 폴더 + 04_export_for_db.py 출력으로 릴리스 생성
python ml/scripts/package_release.py --version v1.1 --bundle outputs/models_v1.1 --export outputs/db_export_v1.1 \
  --available-from 0.8 --status candidate --cycle 1 --parent-version cooling_3h12h_v1.0 \
  --eval-window 0.8 0.9 --metrics metrics.json --gate gate.json --trigger trigger.json
# (활성 시작 시각 deployments 는 판정 파이프라인이 넣는다. 기준 버전만 --deploy-from-first-prediction)

# api 컨테이너 안 (outputs/releases → /app/releases 마운트)
docker compose exec -T api python -m app.jobs.load_release /app/releases/v1.1 --dry-run   # 끝까지 해 보고 되돌림
docker compose exec -T api python -m app.jobs.load_release /app/releases/v1.1 --actor <이름>

# 빈 DB 복원: 모든 릴리스를 부모 먼저 순서로 (DB 에 버전이 이미 있으면 건너뜀). 배포(deploy.yml)·CI 가 쓰는 명령
docker compose exec -T api python -m app.jobs.load_release --all /app/releases --if-empty --wait-db 120
```

종료 코드: 성공 0, 릴리스 오류(검증 실패 등) 2. 결과는 JSON(`counts`, `deployments`, `registered`, 또는 `error`).
`--all` 은 점(.)으로 시작하는 폴더(전송 중 임시 폴더)를 건너뛰고, 부모 릴리스가 없으면 거부한다. `--all --dry-run` 은 DB 없이 파일 검증과 순서 계산만 한다.

## EC2 에 올리기 (GitHub Release + Actions)

```bash
python ml/scripts/publish_release.py --version v1.1 --target local --dry-run   # 로컬 compose 에서 먼저 확인
python ml/scripts/publish_release.py --version v1.1 --dry-run                  # EC2 시험 적재 (DB 변화 없음)
python ml/scripts/publish_release.py --version v1.1                            # EC2 실제 적재
```

1. `outputs/releases/v1.1/` 을 로컬에서 다시 검증하고 `outputs/release_dist/v1.1.tar.gz` 로 묶는다 (같은 릴리스면 같은 바이트).
2. GitHub Release `model-v1.1` 에 첨부 (`gh` CLI). 이미 같은 파일이 있으면 건너뛰고, 내용이 다르면 거부 (`--replace-asset`).
3. `.github/workflows/load-model.yml` 실행 → 러너가 압축 경로·체크섬 검증 → EC2 로 전송 → 임시 폴더에서 시험 적재 → 실제 적재 → `/health/db`.
4. 끝날 때까지 기다리고 실행 URL 을 출력한다. 자세한 운영 절차는 [CICD.md](CICD.md#모델-적재-actions-탭--load-model-또는-로컬-publish-스크립트).

## 화면에 보이는 값 (운영 이력 합성)

각 시각에는 `model_deployments` 가 가리키는 버전 한 개만 보인다. 그래서 중간에 버전이 바뀌어도 그래프는 이어지고, 교대 시각부터 새 모델 값이 나온다.

```sql
SELECT p.*
FROM predictions p
JOIN model_deployments d
  ON d.tool_id = p.tool_id AND d.model_version = p.model_version
 AND p.checkpoint_sec >= d.from_sec AND (d.to_sec IS NULL OR p.checkpoint_sec < d.to_sec)
WHERE p.tool_id = '01M01'
ORDER BY p.checkpoint_sec;
```

API 는 모두 이 합성 조회를 쓴다 (`api/app/composition.py`):

| API | 버전 관련 응답 |
|---|---|
| `GET /api/tools`, `/api/fleet/summary` | 설비별 `model_version`(그 시각 활성 버전). 경보는 그 버전 구간에서 발령된 것만, 유지 종료는 교대 시각에서 잘림 |
| `GET /api/tools/{설비}/predictions` | 점마다 `model_version`, `thr_p1`·`thr_p2` 는 오른쪽 끝(as_of) 시점 버전 값, `threshold_segments` 는 구간별 기준선 |
| `GET /api/v1/models?replay_minutes=` | 버전별 지표·판정·`active_tools`·`available_tools`·`can_activate`·`can_rollback`·`requires_force`·`blocked_reason` |
| `GET /api/v1/ops/kpi?replay_minutes=` | 재생 시각 활성 버전의 판정 지표 + 직전 24시간 표시 예측 신선도 |

## 버전 전환 (`POST /api/v1/models/{버전}/activate`)

본문 `{"replay_minutes": 1234, "reason": "...", "force": false}` (모두 선택), 헤더 `X-MLOps-Token`. 서버 `.env` 의 `MLOPS_CONTROL_ENABLED=true` 일 때만 동작.

- 재생 시각 **다음 순간부터** 새 버전 (재생 시각 체크포인트까지는 기존 버전). 설비별로 그 이후 교대 계획은 지우고, 덮고 있던 구간은 전환 시각에서 끝낸 뒤 `source=manual` 구간을 연다.
- 재생 시각까지 그 버전 예측이 없는 설비(=아직 학습 전)는 건너뛴다. 전환할 설비가 하나도 없으면 409 `model_not_available_at_replay` (미래 모델 금지).
- 판정 `promote` 이거나 이전에 운영된 버전(롤백)이면 바로 전환. 그 외는 409 `promotion_gate_rejected` → `force: true` + `reason` 필수 (없으면 422).
- 이미 그 버전이면 409 `already_active`. 등록 안 된 버전은 409 `model_version_not_registered`.
- `models.status` 는 전환한 버전이 `active`, 직전 `active` 는 `archived`. `model_events` 에 `manual_activate` / `rollback` 과 설비 목록·전환 시각이 남는다.
- 적재기와 같은 advisory lock 으로 직렬화된다.
