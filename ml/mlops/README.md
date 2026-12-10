# 경량 MLOps (재생 기반 재학습 · PostgreSQL 레지스트리)

실시간 수집이 불가해 수집된 데이터의 시간축을 순차 공개하며 "데이터 유입"을 가정한다(재생 시뮬레이션).
학습·추론은 **GitHub Actions 러너(주기 자동 재학습)** 또는 로컬 PC, EC2(t3.micro)는 적재·전환·조회만 한다(학습·서빙 분리).
**MLflow 는 쓰지 않는다** — PostgreSQL 이 유일한 레지스트리다.

## 한눈에 보기
| 무엇 | 어디에 |
|---|---|
| 버전 정보(임계값·지표·판정·재학습 사유) | DB `models` |
| 각 시각·설비에 어떤 버전이 운영 중인지 | DB `model_deployments` (설비별 `[from_sec, to_sec)` 구간) |
| 등록·판정·전환·롤백 감사 이력 | DB `model_events` |
| 버전별 예측·경보·원인·경보 상태 | DB `predictions`·`alarms`·`alarm_causes`·`alarm_state` (`model_version` 열) |
| 모델 파일(18개, 약 1.4MB)·전처리기 | 릴리스 폴더 `outputs/releases/<버전>/bundle` → GitHub Release 첨부 (DB 에 넣지 않음) |

화면(그래프·경보)은 **각 시각에 운영 중인 버전의 값만 이어 붙인다**(운영 이력 합성). 버전을 바꾸면 바꾼 시각 이전은 그대로, 이후는 새 버전 값.
세부 규칙: [docs/MLOPS_RELEASE.md](../../docs/MLOPS_RELEASE.md)

## 전체 흐름
```
① 재생 재학습 사이클 (로컬)       ml/scripts/run_cycles.py
     기준 릴리스(v1.0) → T 마다 재학습 → 그림자 평가 → 게이트 판정 → outputs/releases/<v1.1, v1.2>
② 릴리스 적재                    ml/scripts/publish_release.py
     로컬 compose(--target local) 또는 GitHub Release 업로드 → Actions "Load model" → EC2 api 컨테이너가 DB 적재
③ 운영·전환                      대시보드 모델 정보 창 / POST /api/v1/models/{버전}/activate
     판정 통과 버전 전환, 거절 버전은 사유 입력 강제 전환, 이전 운영 버전 롤백
```

```powershell
# ① 사이클 (기본 경계 .70/.80/.90/1.0 = 재학습 2회, 실데이터 약 23분)
python ml/scripts/run_cycles.py --base-release outputs/releases/cooling_3h12h_v1.0
#    1사이클로 되돌릴 때 (팀원 원래 구현: 70~80% 운영 → .80 재학습 → 80~100% 평가)
python ml/scripts/run_cycles.py --base-release outputs/releases/cooling_3h12h_v1.0 --boundaries 0.70,0.80,1.0

# ② 적재 (부모 버전부터. 로컬 확인 → EC2)
python ml/scripts/publish_release.py --version cooling_3h12h_v1.1 --target local --dry-run
python ml/scripts/publish_release.py --version cooling_3h12h_v1.1 --dry-run     # EC2: 전송·검증·시험 적재 후 되돌림
python ml/scripts/publish_release.py --version cooling_3h12h_v1.1               # EC2: 실제 적재 (gh 로그인 필요)
```

## 주기 자동 재학습 (`.github/workflows/retrain.yml`, `ml/scripts/retrain_next.py`)
사람이 실행하지 않아도 정해진 주기마다 **다음 사이클 하나**를 러너에서 재학습하고 EC2 DB 에 적재한다.
```
매월 1일 00:00 KST (EC2 cron → GitHub API workflow_dispatch, ops/ec2/trigger-retrain.sh) 또는 Actions 탭 수동 실행
 → [러너] mlops-state 받기 → (남은 사이클 있으면) 기준 릴리스·원천 데이터 받기
 → run_cycles --max-cycles 1: 재학습 → 그림자 평가 → 게이트 판정 → 릴리스
 → mlops-state 저장 → model-<버전> 업로드 → [load-model.yml] EC2 적재(시험 적재 → 실제 적재)
```
| GitHub Release | 내용 | 누가 올리나 |
|---|---|---|
| `mlops-data-v1` | 원천 데이터 `ml/data/interim` (parquet 20개 + faults + manifest, 1.6GB) | 1회: `python ml/scripts/retrain_next.py upload-data` |
| `model-<기준 버전>` | 기준(챔피언) 릴리스 | 1회: `publish_release.py --version <기준 버전>` |
| `mlops-state` | `state.tar.gz` = 작업 폴더(끝난 사이클·후보 번들) + 사이클이 만든 릴리스 | 실행마다 교체 |
| `model-<새 버전>` | 이번 사이클 결과 | 실행마다 |

- 주기: 실행 1회 = 데이터 시간 10%(장비별 34~49일, 평균 약 6주) 진행. 경계 .70/.80/.90/1.0 → 실행 2회로 끝나고, 이후 실행은 데이터를 받지 않고 "할 일 없음"으로 끝난다.
- 처음부터 다시: `mlops-state` 릴리스와 사이클이 만든 `model-<버전>` 릴리스를 지운다(같은 버전 이름의 다른 파일은 업로드가 거부됨).
- 복구: 상태를 먼저 저장하고 릴리스를 올리므로, 업로드가 실패해도 다음 실행이 다시 올린다. 적재(load) 작업만 실패하면 그 실행의 **Re-run failed jobs** 로 다시 적재한다.
- 로컬 시험(업로드 없음): `python ml/scripts/retrain_next.py run --dry-run --releases-root <임시> --work-dir <임시>` (기준 릴리스를 임시 폴더에 복사해 둠).
- 러너 사양: 공개 저장소 ubuntu-latest 4코어·16GB. 학습 의존성은 `ml/requirements-train.txt` 로 고정.

## 재학습 사이클 규칙 (`ml/mlops/cycles.py`)
- 경계는 설정값(`CYCLE_BOUNDARIES` / `--boundaries`). 사이클 k: `b[k]` 에서 재학습, `[b[k], b[k+1])` 그림자 평가, `b[k+1]` 에서 판정.
- 누수 방지: 학습 폴드 끝 `T-.20, T-.125, T-.05`, 전처리 통계도 폴드 끝 72시간 전까지, 임계값 보정 `[T-.05, T)`, 그림자 평가는 `T_next` 까지만 읽음, 평가 끝 48시간(라벨 성숙)은 제외. 트리 수·가중치는 기준 모델 고정(탐색 없음).
- 오경보 예산은 **기준 번들의 보정 목표** = 처음 학습의 운영점. 운영 기준 `cooling_3h12h_v1.0` 은 config 운영점 FA_2.0 → manifest `thresholds.cal_fa_wk_p2 = 2.0` → **승격 상한·후보 임계값 보정 상한 모두 2.0/주**. 후보 manifest 에도 같은 목표를 물려줘 승격 후 다음 기준이 돼도 유지된다. (구형 6h24h `d0_unweighted` 는 키 이름 `thr_p2_cal_1p5_fa_wk` 로 1.5/주)
- 판정 → 릴리스 상태: 중간 사이클 승격 = `active` + 다음 경계부터 설비별 교대 기록, 마지막 사이클 승격 = `approved`, 그 외 `rejected`.
- 같은 `--work-dir` 로 다시 실행하면 끝난 사이클은 건너뛴다. `--max-cycles 1` 이면 다음 사이클 하나만 돌린다(주기 재학습).

## 승격 게이트 (`ml/mlops/gate.py`) — 모두 통과해야 승격
1. 통합 주간 오경보 ≤ 예산: 20대와 `03M02` 제외 19대 모두.
2. 20대 사건 재현율·F2 가 기존 운영 모델보다 낮아지지 않음 (하나라도 떨어지면 hold).
3. 19대 사건 재현율·F2 도 같음.
4. 무결성: 입력·확률·결정성·경보 상태머신·학습 경계 감사·판정 단계 읽기 범위·**챔피언 평가 예측 = DB 예측**.
5. 평가 구간 관측 고장 30건 이상 (적으면 우연일 수 있어 hold).

판정 사유 `gate.reason` 은 **실패한 지표만 운영 모델 → 후보 값과 함께** 적고 release.json·DB·화면에 남는다. 지표별 근거는 `gate.failures`.

| 실패 | 사유 예 |
|---|---|
| 재현율 | `20대 재현율 퇴행(63.5% → 57.7%)` |
| F2 | `19대 F2 퇴행(0.589 → 0.563)` |
| 오경보 | `20대 오경보 예산 초과(2.31/주 > 2)` |
| 고장 수 | `평가 고장 수 부족(25건 < 30)` |
| 무결성 | `파이프라인 무결성 실패(champion_matches_db_predictions)` |

## 운영 감시와 재학습 트리거 (`ml/mlops/monitor.py`)
| 신호 | 기준 |
|---|---|
| 정기 | 사이클 경계 도래 (재학습 주기) |
| 오경보 | 닫힌 주 기준 3주 연속 예산 초과 |
| 분포 변화 | 센서 PSI > 0.25 (보정 구간 대비). 정확도 저하의 직접 증명은 아님 |
| 입력 품질 | 유효 기록 비율 미달 시 hold |

자동으로 전환하지 않는다. 사유는 릴리스의 `trigger` 에 기록되고, 같은 게이트를 거친다.

## 실측 결과: 운영 기준 `cooling_3h12h_v1.0` (3h·12h, 승격 예산 2.0/주)
기준 모델 시험 구간(70~100%, 20대): 재현율 73.1%(125/171) · F2 0.562 · 오경보 1.68/주 · 출동 적중 29.2%(165/565) · 리드타임 중앙값 5.65h.

| 버전 | 학습 T | 평가 구간 | 비교 대상 | 재현율(20대) | F2(20대) | FA/주(20대) | 판정 |
|---|---|---|---|---|---|---|---|
| `cooling_3h12h_v1.1` | .80 | .80~.90 | v1.0 | 64.0% → 64.0% | 0.489 → 0.495 | 2.12 → 1.91 | **promote → active** (.90 부터 운영) |
| `cooling_3h12h_v1.2` | .90 | .90~1.0 | v1.1 | 58.5% → 63.4% | 0.519 → 0.520 | 0.63 → 0.93 | **promote → approved** (마지막 사이클) |

- 19대(03M02 제외)도 같은 방향: v1.1 재현율 45.5% 동일·F2 0.347 → 0.350·FA 1.87 → 1.65 / v1.2 재현율 58.5% → 63.4%·F2 0.519 → 0.524.
- 개선 폭이 작다(F2 +0.001~0.006). "퇴행 없이 오경보 예산 안"이라는 게이트 조건을 근소하게 충족한 승격이다.
- v1.1 평가 구간에서 기존 v1.0 의 FA(2.12)가 예산을 넘었다. 게이트는 후보에만 예산을 적용한다.
- 로컬(Windows) 실측. 러너(Linux)는 부동소수 차이로 지표가 소수 둘째 자리에서 달라질 수 있다(6h24h 실측 때 FA 0.99 ↔ 0.955).

### 이전 기준 `d0_unweighted_v1.0` (6h·24h, 예산 1.5/주) — 참고
| 버전 | 학습 T | 평가 구간 | 재현율 | F2 | FA/주 | 판정 |
|---|---|---|---|---|---|---|
| `d0_unweighted_v1.1` | .80 | .80~.90 | 0.635 → 0.577 | 0.556 → 0.538 | 1.45 → 0.99 | rejected |
| `d0_unweighted_v1.2` | .90 | .90~1.0 | 0.619 → 0.643 | 0.589 → 0.563 | 0.48 → 0.78 | rejected |

- 대리 시뮬레이션(재학습 시점 .75~.95 조합 31개)에서도 승격 0회였다.
- 한계(두 기준 공통): 18피처·트리 수 설계 때 70~100% 결과를 본 상태라 기준 모델이 재생 평가에서 유리하다.

## 폴더와 파일
| 위치 | 역할 |
|---|---|
| `ml/mlops/cycles.py`, `ml/scripts/run_cycles.py` | 재생 재학습 사이클 오케스트레이터 |
| `ml/mlops/release.py`, `ml/scripts/package_release.py` | 릴리스 폴더(번들·CSV 4종·release.json·SHA256SUMS) 생성·검증 |
| `ml/mlops/publish.py`, `ml/scripts/publish_release.py` | 로컬 적재 / GitHub Release 업로드 + Load model 실행 |
| `ml/mlops/gate.py`, `monitor.py`, `recalibrate.py`, `evaluation.py` | 게이트·감시·임계값 보정·지표 |
| `ml/mlops/logging_config.py` | Python 표준 `logging` 공용 설정 (`--log-level` · `WAFERS_LOG_LEVEL` · `LOG_LEVEL`, `stderr` 분리) |
| `ml/mlops/runtime/` | 폴드별 전처리·예측·경보 상태머신 (scripts 와 같은 결과인지 검사함) |
| `api/app/jobs/load_release.py` | 적재기 (sha 검증 → 한 트랜잭션 적재, 실패 시 전체 롤백) |
| `api/app/routers/mlops.py` | 버전 목록·전환/롤백·KPI API |
| `.github/workflows/load-model.yml` | EC2 적재 워크플로 (수동 실행 + retrain.yml 에서 호출) |
| `.github/workflows/retrain.yml`, `ml/scripts/retrain_next.py`, `ml/requirements-train.txt` | 주기 자동 재학습 (러너) |

팀원 1사이클 데모(파일 레지스트리 `registry/state.json` 기반): `05_monitor_drift.py`, `06_retrain_and_gate.py`, `07_shadow_eval.py`, `run_rolling_demo.py`, `verify_run.py`, `rollback.py`, `run_mlops_bridge.py`.
로컬 실험용으로만 남아 있고 배포·DB·대시보드 경로에서는 쓰지 않는다 (API 는 5단계에서 DB 기반으로 교체됨).

## 검증
```powershell
python -m pytest -q ml/tests                       # ML 핵심·로깅 레벨·사이클·게이트·누수·결정성·주기 재학습 (175건: test_logging_config.py, test_ml_core_unit.py, test_mlops_cycles.py, test_retrain_next.py, test_mlops_smoke.py)
$env:WAFERS_TEST_DATABASE_URL="postgresql://<user>:<pw>@127.0.0.1:5433/<db>"
python -m pytest -q api/tests                      # 적재기·운영 이력 합성·전환 API (실제 PostgreSQL, 임시 DB 생성 후 삭제)
```
