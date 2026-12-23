# `outputs/` 산출물 폴더 안내

이 폴더에는 ML 스크립트(`01_train.py` ~ `04_export_for_db.py`, `package_release.py`)를 실행하거나 모델 릴리스를 받았을 때 생성되는 **모델, 중간 캐시, 예측·경보 결과, DB 적재용 CSV**가 모입니다.

> **Git 주의**: 이 `README.md`와 `.gitkeep`을 제외한 `outputs/` 안의 모든 데이터·모델·CSV 파일은 `.gitignore`에 의해 GitHub에 올라가지 않습니다. 처음 클론했을 때는 비어 있는 것이 정상입니다.

---

## 1. 폴더 구조 한눈에 보기

```text
outputs/
├── README.md                  # 지금 보고 있는 안내서 (Git 추적)
├── models/                    # [01 학습 결과 / 릴리스 bundle] 3h·12h 18개 모델 + 설정 + 전처리기
│   ├── preprocessors/         #   폴드별 정규화·PM 기준선 JSON 3개
│   ├── final_ensemble_manifest.json
│   ├── feature_subsystem_mapping_18.csv
│   └── p1_3h_* / p2_12h_*     #   LightGBM(.txt) · XGBoost(.json) · CatBoost(.cbm) × 3폴드
├── fold_cache/                # [01 또는 02/04 자동 생성] 폴드별 18피처 캐시 3개
│   ├── ref_0.400.parquet
│   ├── ref_0.475.parquet
│   └── ref_0.550.parquet
├── inference_*/               # [03 실행 시 생성] 배치 추론·경보·원인진단 결과
│   ├── predictions.parquet
│   ├── alarms.csv
│   └── alarm_causes.json
├── db_export/                 # [04 실행 시 생성] PostgreSQL DB 적재용 CSV 4종
│   ├── predictions.csv
│   ├── alarms.csv
│   ├── alarm_causes.csv
│   └── alarm_state_final.csv
├── eval.json                  # [02 --out-json 실행 시 생성] 테스트 구간 평가 요약 (트랙·subset별, 95% CI)
├── releases/<버전>/           # [package_release.py] 적재기(load_release)가 읽는 릴리스 폴더 (예: cooling_3h12h_v1.0)
└── release_dist/<버전>.tar.gz # [publish] GitHub Release 첨부·EC2 전송용 묶음
```

---

## 2. 어떤 폴더가 언제 만들어지나요?

| 폴더 | 누가 / 언제 만드나요? | 이 폴더의 목적 |
|---|---|---|
| **`models/`** | `01_train.py` 실행 시 생성, 또는 GitHub Release `model-cooling_3h12h_v1.0` 의 `bundle/` 을 복사 | 추론·평가·DB 내보내기(`02`~`04`)에 필요한 학습 완료 모델 18개와 전처리 기준 저장 |
| **`fold_cache/`** | `01_train.py` 실행 시 자동 저장 (또는 `02`·`04`가 `ml/data/interim/`에서 자동 산출 후 저장) | 4초 원천 데이터를 10분 단위 18피처로 미리 계산해 둔 캐시. 한 번 생기면 `02`·`03`·`04`를 매번 다시 계산하지 않고 몇 초 만에 실행 |
| **`inference_*/`** | `03_predict.py --out-dir outputs/inference_이름` 실행 시 생성 | 지정한 장비(또는 20대 전체)의 예측 확률·발령 경보·원인 진단 결과를 확인하는 폴더 |
| **`db_export/`** | `04_export_for_db.py --out-dir outputs/db_export` 실행 시 생성 | PostgreSQL DB 적재용 CSV 4종 저장 (`ml/scripts/package_release.py` 로 모델 묶음과 함께 `outputs/releases/<버전>/` 릴리스로 묶어 적재기가 DB 에 넣음, `docs/MLOPS_RELEASE.md`) |
| **`releases/`** | `ml/scripts/package_release.py` 실행 또는 릴리스 tar.gz 해제 | 모델 묶음 + DB CSV 를 버전 단위로 묶은 폴더. 형식은 `docs/MLOPS_RELEASE.md` |

---

## 3. 폴더별 주요 파일 상세 설명

### 3-1. `outputs/models/` (학습된 모델 묶음)
- **`p1_3h_*.{txt,json,cbm}` (9개)**: 3시간 내 냉각손실 긴급 경보 모델 (LightGBM·XGBoost·CatBoost × 3폴드)
- **`p2_12h_*.{txt,json,cbm}` (9개)**: 12시간 내 냉각손실 예방 경보 모델 (LightGBM·XGBoost·CatBoost × 3폴드)
- **`preprocessors/preprocessor_fold{1,2,3}_ref{0.400,0.475,0.550}.json` (3개)**: 각 폴드의 과거 학습 구간만으로 계산한 장비·레시피별 정상 기준(중앙값·IQR)과 PM 기준선. **원천 데이터 추론 시 3개 모두 필요**합니다.
- **`final_ensemble_manifest.json`**: 18피처 순서, 폴드/모델 가중치, 예측 구간(`horizons_hours: [3, 12]`), 임계값(`thr_p1 0.081336`, `thr_p2 0.127950`), 보정 목표(`cal_fa_wk_p2 2.0`), 트리 수 제한 등 모델 설정 요약.
- **`feature_subsystem_mapping_18.csv`**: 18개 피처를 6개 설비 부위와 현장 권장 점검 조치로 연결하는 매핑표.

### 3-2. `outputs/fold_cache/` (10분 단위 18피처 캐시)
- **`ref_0.400.parquet` / `ref_0.475.parquet` / `ref_0.550.parquet`**:
  각 폴드 기준(장비별 앞 40% / 47.5% / 55% 구간까지만 정상 기준 적합)으로 만든 10분 체크포인트 피처표입니다. 미래 데이터 누수를 막기 위해 폴드 3개 파일을 분리해서 관리합니다.

### 3-3. `outputs/inference_*/` (`03_predict.py` 실행 결과)
- **`predictions.parquet`**: 모든 10분 체크포인트의 예측 결과표.
- **`alarms.csv`**: 단순 확률이 아니라 운영 규칙(**최신 기록 가동 + 2회 연속 임계 초과 + 12시간 재알림 억제 + 긴급 승격**)을 통과해 **실제 울린 경보 목록**.
- **`alarm_causes.json`**: 발령된 각 경보(`alarm_id`)마다 18개 피처가 위험도를 얼마나 올렸는지/낮췄는지(근사 TreeSHAP)와 의심 설비 부위·권장 점검 조치를 담은 JSON. *(경보가 0건이거나 `--no-shap` 옵션이면 생성되지 않음)*

### 3-4. `outputs/db_export/` (`04_export_for_db.py` 실행 결과 — DB 적재 전용)
- **`predictions.csv`**: 테스트 구간(70~100%) 20대 전체의 10분 예측치 (378,861행) → DB `predictions` 테이블 적재용.
- **`alarms.csv`**: 테스트 구간 전체 발령 경보 (565건, 승격 시 부모 경보 연결 포함) → DB `alarms` 테이블 적재용.
- **`alarm_causes.csv`**: 전 경보 × 18피처 원인 기여도 (10,170행) → DB `alarm_causes` 테이블 적재용.
- **`alarm_state_final.csv`**: 테스트 종료 시점 20대별 쿨다운·연속 카운터 스냅샷 (20행) → DB `alarm_state` 테이블 적재용.

---

## 4. 자주 나오는 컬럼 쉬운 풀이

| 컬럼명 | 뜻 | 읽는 법 / 참고 |
|---|---|---|
| `tool_id` / `tool` | 장비 식별 코드 (`01M01`~`10M02`) | 총 20대 |
| `checkpoint_ts` / `checkpoint_sec` | 10분 판단 시점 (원본 익명 정수초) | 실제 달력 날짜가 아닌 경과 초 |
| `is_fresh` | 최근 30분 안에 식각 기록이 있는지 (`True`/`False`) | `False`면 비가동 공백 구간 → 경보 판단 보류 |
| `window_age_minutes` | 마지막 식각 시점으로부터 지난 시간(분) | 30분 초과 시 `is_fresh = False` |
| `p1_prob` / `p2_prob` | **3시간 긴급 / 12시간 예방 고장 확률** (`0.0 ~ 1.0`) | 화면 표시·경보 판단에 사용 (`P1 ≥ 0.0813`, `P2 ≥ 0.1280`) |
| `p1_logit` / `p2_logit` | 확률로 바꾸기 직전의 **모델 원점수(로그 오즈)** | `0` = 50%, 음수 = 낮음, 양수 = 높음. 앙상블 합산·SHAP 검산용 내부 값 |
| `r2_triggered` / `r4_triggered` | 고압(`pressure_high`) 재가동 점검 규칙 발동 여부 | `R2`: 12h+ 정지 후 재가동 2h 이내 / `R4`: `R2` 또는 최근 24h 고압 재발 |
| `shap_logit` | 해당 피처가 위험 점수(로짓)에 더한 기여도 | 양수(`risk`) = 위험 상승 요인, 음수(`protective`) = 위험 완화 요인 |

---

## 5. 초심자 빠른 실행 흐름

자세한 설치와 실행 예시는 [ml/README.md](../ml/README.md)를 참고하세요.

```powershell
# 원천 데이터 받기 (한 번만, 약 1.6GB, gh 로그인 필요) — ml/data/interim/ 에 장비 parquet 20개 + faults + manifest
gh release download mlops-data-v1 --dir ml/data/interim

# (선택) 모델을 직접 새로 학습할 때만 실행 — 이미 outputs/models/에 모델 묶음을 두었으면 생략 가능
python ml/scripts/01_train.py

# 테스트 성능 평가 (outputs/fold_cache가 없으면 ml/data/interim에서 자동 생성·저장)
python ml/scripts/02_evaluate.py --with-ci

# 배치 추론 (outputs/inference_run/ 생성)
python ml/scripts/03_predict.py --fold-cache-dir outputs/fold_cache --out-dir outputs/inference_run

# DB 적재용 CSV 4종 생성 (outputs/db_export/ 생성)
python ml/scripts/04_export_for_db.py --out-dir outputs/db_export
```
