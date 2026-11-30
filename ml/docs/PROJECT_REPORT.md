# 이온 밀 식각 장비 냉각계통(FlowCool) 고장 예지보전 프로젝트 보고서

> **데이터셋:** PHM 2018 Data Challenge (Ion Mill Etching, 장비 20대, 4초 간격 센서, 장비당 약 338~489일)  
> **대상 고장:** 냉각계통(FlowCool) 3종 — 압력 저하(`pressure_low`), 압력 과다(`pressure_high`), 누설(`leak`) + 통합 냉각 손실(`cooling_loss` = 저압+누설)  
> **작성 기준:** 전체 파이프라인(`00~09`) 개선 및 재실행 완료본

---

## 1. 핵심 요약 (Executive Summary)

PHM 2018 이온 밀 식각 장비 20대의 4초 간격 센서 데이터를 기반으로 냉각계통 고장 조기경보 파이프라인을 구축하고, 초기 베이스라인에서 확인된 **데이터 왜곡(극단 스파이크·무가동 연타 알람·공백 누수)**과 **심각한 과적합(`valid 0.405 → test 0.138`)**을 구조적으로 해결했습니다.

### 개선 전후 핵심 성과 (평가 기간 `fresh_only` 기준)

| 평가 항목 | 개선 전 | 개선 후 | 변화 |
|---|---:|---:|---|
| **전체 고장(24h) 순수 센서 모델** (`05`번) | PR-AUC `0.160` (`iter=4`) | **`0.252`** (`core_sensor`, 61개) | **+58%**, 초발 탐지 **72.6%** (규칙 30.4%) |
| **`pressure_low`(24h) 순수 센서 모델** (`06`번) | PR-AUC `0.136` | **`0.222`** (`core_sensor`) | **+63%**, 초발 탐지 **59%** (규칙 35%) |
| **`leak`(24h) LightGBM 전체** (`06·08`번) | PR-AUC `0.023` (lift 3.3) | **`0.111`** (lift **15.4**, ROC `0.873`) | **4.8배 상승**, 주간 오경보 `0.6회/주` (48h `0.147`) |
| **`cooling_loss`(24h, 저압+누설 통합)** (`06`번) | 미적용 | PR-AUC **`0.373`** (48h **`0.467`**) | 전체 탐지 **76%**, 초발 **51%**, `1.7회/주` |
| **모델 8종 일반화 (`pressure_low` 24h)** (`08`번) | HGB `0.208` / MLP `0.125` / GRU `0.106` | **HGB `0.382` / MLP `0.262` / GRU `0.295`** | 전 모델 과적합 대폭 완화 (`LGBM 0.50/0.47/0.39`) |
| **기준 모델(`04`번, 24h 전체)** | ROC `0.773`, 탐지 `54.7%`, `iter=12` | **ROC `0.815`, 탐지 `74.5%`**, `iter=469` | 조치가능(≥1h전) 탐지 **71.2%**, 선행시간 중앙값 **17.9h** |

---

## 2. 데이터 특성 및 초기 문제 진단

### 2.1 고장 분포와 반복·연쇄 구조
초기 1시간 병합 기준 1,091건(`pressure_low` 701, `pressure_high` 278, `leak` 112)을 전수 분석한 결과, 다음의 구조적 특성이 확인되었습니다.

1. **무가동 정지 중 반복 알람:**
   - `pressure_high`의 **27.0%(75건)**는 직전 24시간 센서 기록이 0행, **56.5%(157건)**는 마지막 기록 후 1시간 이상 공백 상태에서 발생했습니다.
   - `pressure_high`의 **17.6%(49건)**, `leak`의 **17.9%(20건)**는 직전 고장 이후 센서 기록이 단 1행도 없는 정지 상태에서 연달아 기록되었습니다(예: `01M02` 77시간 정지 중 `pressure_high` 14건, `07M01` 18시간 공백 중 `leak` 5건).
2. **장기 에피소드 군집 및 장비 편중:**
   - 1h 병합 기준에서도 `pressure_low`의 **45.4%가 24h 이내, 73.3%가 72h 이내** 동일 유형으로 재발하며, 상위 3대(`03M02` 298, `09M01` 125, `08M01` 67)가 전체 저압 고장의 **69.9%**를 차지합니다.
   - `leak` 112건 중 **69.6%(78건)**는 24h 내 타 고장 뒤에 연쇄 발생하며, **20.5%(23건)**는 `pressure_low` 직후 2시간 이내에 발생합니다.
3. **식각 중 극단 스파이크로 인한 표준화·잔차 붕괴:**
   - 20대 중 14개 장비의 식각 중(`shutter=1`) `FLOWCOOLPRESSURE`에 `7.5~16.6` 스파이크가 존재합니다. 예컨대 `03M02`는 정상 레시피가 `0.167 ± 0.015`이지만 `recipe 253`의 `9.1262` 스파이크(43,443행) 때문에 `std`가 **74배(`0.015 → 1.11`) 팽창**합니다(`02M02` 20배, `04M01`/`10M01` 유량 `std`는 400~500배).
   - 이로 인해 기존 `mean/std` 표준화와 전체 레시피 OLS 2차 잔차(`np.polyfit`)가 실제 냉각 열화 신호를 압축·왜곡했습니다.
4. **정비 기록 부재와 내재된 PM 프록시:**
   - 별도 정비 로그는 없으나 `ETCHSOURCEUSAGE`, `ETCHAUXSOURCETIMER`, `ETCHAUX2SOURCETIMER`에 장비당 **6~25회의 톱니형 급감 리셋(`dv < -0.5`)**이 존재해 부품 교체/PM 경계로 활용 가능합니다.
   - 반대로 기존 파이프라인은 이 누적 카운터를 52개 컬럼(`__last` 및 z통계)으로 넣어 시간 분할에서 시점 좌표를 암기하는 과적합 원인이 됐습니다.
5. **기존 파이프라인의 과적합·누수 원인:**
   - 10분 간격 확인 시점으로 고장 1건이 유사한 144행으로 복제되고, 44.3%의 비가동(stale) 행이 학습에 포함됨.
   - `num_leaves=63, min_child_samples=200, scale_pos_weight=neg/pos(20~300)` 조합으로 `best_iteration=4~12`만에 개별 사건을 암기.
   - `HistGradientBoostingClassifier`의 `validation_fraction=0.1`이 시계열 행을 무작위 분할해 내부 검증 누수 유발.
   - `window_age_minutes`가 순수 센서 묶음(`sensor_signal`)에 혼입돼 `pressure_high` 센서 성능 착시 발생.

---

## 3. 파이프라인 개편 내역

| 영역 | 수정 파일 | 핵심 변경 내용 |
|---|---|---|
| **사건·에피소드 정제** | `scripts/common.py`<br>`scripts/01_eda.py` | - 두 고장 사이 식각 가동 **20분(300행) 미만**이면 무가동 연타로 병합 (`1,091건 → 968건`)<br>- 직전 동일 유형 고장 이후 **달력 ≥24h AND 식각 ≥6h** 경과 사건을 독립 초발(`is_onset`, 총 **565건**)로 표시, 관측 가능 사건(직전 24h 식각 ≥30행, **901건**) 태깅<br>- `cooling_loss`(`pressure_low + leak`) 통합 타겟 추가<br>- 분할 경계 퍼지(purge) **`24h → 72h`** 확대 |
| **강건 피처 엔지니어링** | `scripts/03_build_features.py`<br>`docs/FEATURE_REFERENCES.md` | - **`median / IQR(MAD 보완)`** + **`(recipe, recipe_step) → recipe → tool`** 3단계 계층 정규화<br>- 상하위 1% 극단치 제거 후 레시피별 강건 선형 잔차 **`압력 = f(유량, 빔전류)`**<br>- 30분 이상 공백을 넘지 않는 **세션 제한 `w100`**, 고차모멘트(`skew/kurt/crest/shape` 68개) 및 누적 카운터 52개 제거 (`227개 → 169개`)<br>- **7일 드리프트(`6h vs 7d`, `24h vs 7d`)**, 냉각·진공 4채널 **방향성 극값(`min/max`) 및 `±3σ` 이탈 비율**, **카운터 리셋(추정 PM) 경과·식각시간·리셋 기준선 대비 드리프트**, 최근 24h/7d **실제 식각 가동 부하**, **비식각 1h 압력 오버슈트** 추가<br>- 고장 유발 공백을 멈춤·재가동 피처에서 제외하고 `window_age_minutes`를 센서 묶음에서 분리 |
| **과적합 차단·모델링** | `scripts/modeling.py`<br>`scripts/04~09` | - 학습 행을 **가동 중(`fresh`) + 1시간 스트라이드(`stride=6`) + 에피소드 균등 가중치(단일 장비 상한 20%) + 완화된 양성 가중치(`sqrt`, 상한 5)**로 통일<br>- LightGBM·XGBoost 얕은 트리(`max_depth=3, num_leaves=7, reg_alpha=10, reg_lambda=50, min_split_gain=1.5, n_estimators=600`), `binary_logloss` 조기종료<br>- `HistGradientBoosting` 랜덤 내부 분할 누수 제거(`early_stopping=False`)<br>- MLP/GRU 은닉층 축소(`64→32`), `Dropout(0.4)`, `AdamW(weight_decay=1e-2)` 적용 |
| **평가 지표 현실화** | `scripts/modeling.py`<br>`scripts/04~09` | - 모든 비교표에 **`train / valid / test` PR-AUC**, **장비별 PR-AUC 중앙값**, **Leave-Tools-Out `GroupKFold(5-fold)`** 추가<br>- **초발(`onset`) 탐지율**, **조치 가능 선행시간(≥1h 전) 탐지율**, **선행시간 중앙값** 분리 보고<br>- **디바운싱(연속 2시점=20분) + 12h 쿨다운** 적용 **장비당 주간 오경보 에피소드(`FA/wk`)** 도입 |

---

## 4. 실험 결과

전체 처리 데이터는 20대 합계 **1,261,702행**(피처 169개)이며, 장비별 시간순 분할(학습 `0~60%` 748,890행 / 검증 `60~70%` 118,165행 / 평가 `70~100%` 377,421행 / 경계 72h 퍼지 17,226행)을 적용했습니다. 평가 시점 중 최근 30분 내 식각 기록이 있는 **`fresh_only` 비중은 55.7%**입니다.

### 4.1 기준 모델 (`04_train_baseline.py`, 전체 고장 24h)

| 모델 | train PR (`fresh`) | valid PR (`fresh`) | test PR (`fresh`) | test PR (`all`) | ROC-AUC | 전체 탐지 | 조치가능(≥1h전) | 초발 탐지 | 선행 중앙값 | `FA/wk` | `best_iter` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic | 0.445 | 0.369 | 0.227 | 0.227 | 0.763 | 52.4% | 49.4% | 42.4% | 16.7h | 1.63 | - |
| **LightGBM** | **0.515** | **0.455** | **0.351** | **0.304** | **0.815** | **74.5%** | **71.2%** | **58.2%** | **17.9h** | **2.49** | **469** |

- 기존 LightGBM(`best_iteration=12`, ROC `0.773`, 탐지 `54.7%`) 대비 안정적으로 수렴하며 탐지율과 선행시간(중앙값 17.9h)이 크게 개선되었습니다.

### 4.2 피처 묶음별 비교 (`05_compare_feature_groups.py`, 24h `fresh`, 무작위=0.062)

| 실험 | 피처 수 | train PR | valid PR | test PR | 장비 중앙값 | ROC-AUC | 전체 탐지 | 초발 탐지 | `FA/wk` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rule_since_fault` | 1 | 0.331 | 0.355 | 0.257 | 0.045 | 0.806 | 58.1% | 30.4% | 1.9 |
| `lgbm_history_only` | 6 | 0.434 | 0.423 | 0.320 | 0.070 | 0.802 | 55.6% | 31.9% | 1.6 |
| **`lgbm_core_sensor`** | **61** | **0.514** | **0.349** | **0.252** | **0.059** | **0.770** | **73.0%** | **72.6%** | **5.3** |
| `lgbm_sensor_signal` | 141 | 0.522 | 0.350 | 0.236 | 0.096 | 0.761 | 66.4% | 60.0% | 3.8 |
| `lgbm_without_history` | 163 | 0.552 | 0.347 | 0.222 | 0.117 | 0.766 | 61.4% | 55.6% | 3.2 |
| **`lgbm_all`** | **169** | **0.515** | **0.455** | **0.351** | **0.083** | **0.834** | **70.1%** | **48.9%** | **2.6** |

- **핵심 발견:** 고장 이력 기반(`rule_since_fault`, `lgbm_history_only`)은 재발 덕분에 PR-AUC가 높지만 **초발 탐지율이 30~32%**에 불과합니다. 반면 고장 이력을 완전히 뺀 **`lgbm_core_sensor`(61개)**는 테스트 PR-AUC가 기존 `0.160 → 0.252`(+58%, 무작위 대비 4.1배)로 상승했고 **초발 탐지율 72.6%**를 달성했습니다.

### 4.3 고장 유형별·초발·통합·장비분할 비교 (`06_train_by_fault_type.py`, 24h `fresh`)

| 유형 | 실험 | 양성 비율 | train PR | valid PR | test PR | 장비 중앙값 | `GroupKFold` | ROC-AUC | 전체 탐지 | 초발 탐지 | `FA/wk` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pressure_low` | `rule_since_same_type` | 0.040 | 0.344 | 0.392 | 0.332 | 0.051 | - | 0.868 | 67% (165) | 35% (78) | 1.1 |
| `pressure_low` | **`type_core_sensor`** | 0.040 | 0.542 | 0.371 | **0.222** | 0.041 | 0.077 | 0.757 | 64% (165) | **59%** (78) | 4.1 |
| `pressure_low` | **`type_all`** | 0.040 | 0.503 | 0.472 | **0.385** | 0.056 | - | 0.858 | **74%** (165) | 46% (78) | 1.6 |
| `pressure_low` | `onset_core_sensor` | 0.027 | 0.455 | 0.155 | 0.062 | 0.049 | 0.070 | 0.718 | 58% (78) | - | 4.0 |
| `pressure_high` | `rule_since_same_type` | 0.019 | 0.104 | 0.019 | 0.074 | 0.026 | - | 0.826 | 75% (59) | 68% (47) | 5.8 |
| `pressure_high` | `type_core_sensor` | 0.019 | 0.357 | 0.017 | 0.022 | 0.049 | 0.014 | 0.558 | 68% (59) | 64% (47) | 9.0 |
| `pressure_high` | `type_all` | 0.019 | 0.445 | 0.047 | 0.036 | 0.036 | - | 0.716 | 17% (59) | 9% (47) | 0.4 |
| `leak` | `rule_since_same_type` | 0.007 | 0.184 | 0.011 | 0.159 | 0.011 | - | 0.838 | 65% (26) | 40% (15) | 0.7 |
| `leak` | `type_sensor_signal` | 0.007 | 0.317 | 0.021 | **0.031** | 0.046 | - | 0.687 | 31% (26) | 27% (15) | 1.1 |
| `leak` | **`type_all`** | 0.007 | 0.453 | 0.017 | **0.111** | **0.082** | - | **0.873** | 50% (26) | **47%** (15) | **0.7** |
| **`cooling_loss`** | **`type_core_sensor`** | 0.044 | 0.536 | 0.370 | **0.226** | 0.038 | **0.086** | 0.758 | 55% (184) | **49%** (89) | 3.3 |
| **`cooling_loss`** | **`type_all`** | 0.044 | 0.543 | 0.471 | **0.373** | 0.062 | - | **0.863** | **76%** (184) | **52%** (89) | **1.9** |

### 4.4 라벨 구간 비교 (`07_compare_label_windows.py`, `fresh_only` 핵심 요약)

- **`pressure_low` (`all`):** `1h` PR-AUC `0.039` (lift **13.0**) → `6h` `0.136` (lift **11.2**) → `24h` `0.385` (lift **9.6**) → `48h` **`0.451`** (lift 6.8). 순수 센서(`core_sensor`)도 `1h` lift **8.1**, `24h` `0.222`(lift **5.5**), `48h` `0.262`(`sensor_signal`)로 전 구간에서 무작위 대비 뚜렷한 개선을 확인했습니다.
- **`cooling_loss` (`all`):** `1h` lift **14.7**, `6h` `0.155`(lift **11.3**), `24h` **`0.373`**(lift 8.4), `48h` **`0.467`**(lift 6.3, 전체 탐지 81%, 초발 61%, `FA/wk 2.5`).
- **`leak` (`all`):** `24h` `0.111`(lift **15.4**), `48h` **`0.147`**(lift **11.1**, 장비 중앙값 `0.147`, `FA/wk 0.7`); 순수 센서(`sensor_signal`)도 `48h` `0.070`(lift **5.2**)으로 기존(`0.025`, lift 1.9) 대비 2.8배 개선되었습니다.
- **`pressure_high`:** `all_checkpoints` 기준 `6h all` PR-AUC `0.055`(lift 7.5), `24h all` `0.150`(lift 5.2, 장비 중앙값 `0.137`)이나, `fresh_only`에서는 `6h 0.013` / `24h 0.034`로 약합니다. 직전 공백·재가동 맥락에 강하게 의존하는 고장 특성이 그대로 드러납니다.

### 4.5 모델 8종 비교 (`08_compare_models.py`, `fresh_only` 기준)

| 모델 | `pressure_low` (24h)<br>test PR (전→후) | `leak` (24h)<br>test PR (전→후) | `cooling_loss` (24h)<br>test PR (`FA/wk`) | 비고 |
|---|---:|---:|---:|---|
| `rule_since_same_type` | 0.336 → `0.332` | 0.159 → `0.159` | `0.334` (1.0) | 재발 중심 기준선 |
| `logistic` | 0.178 → `0.174` | 0.017 → **`0.041`** | `0.213` (1.8) | `leak` 장비 중앙값 `0.151` |
| `random_forest` | 0.397 → `0.345` | 0.049 → **`0.102`** | `0.351` (1.1) | `leak` `FA/wk 0.2` |
| `hist_gradient_boosting` | 0.208 → **`0.382`** | 0.020 → **`0.055`** | `0.354` (0.9) | 내부 누수 제거로 대폭 개선 |
| `xgboost` | 0.320 → **`0.370`** | 0.050 → **`0.101`** | `0.369` (0.8) | `train/val/test` 가장 안정 |
| **`lightgbm`** | 0.418 → **`0.385`** | 0.023 → **`0.111`** | **`0.373`** (1.7) | 전체 최고 균형 (5초 학습) |
| `mlp` | 0.125 → **`0.262`** | 0.014 → **`0.028`** | `0.287` (2.0) | 2.1배 개선 |
| `gru` | 0.106 → **`0.295`** | 0.011 → **`0.029`** | `0.308` (1.7) | 2.8배 개선 |

> 참고: 기존 `pressure_low` LightGBM `0.418`은 무가동 연타·24h 짧은 퍼지·동일 시점 중복 평가가 포함된 수치이며, 정제된 사건·72h 퍼지·과적합 억제 후 **전 모델군(HGB·XGB·MLP·GRU)의 성능이 일제히 상향 평준화**되고 `train/valid/test` 격차가 안정화됐습니다.

### 4.6 목표 탐지율별 임계값 트레이드오프 (`09_recall_targets.py`, `fresh_only`)

| 유형 | 모델 | 기준 | 전체 탐지 | 초발 탐지 | 정밀도 | `FA/wk` |
|---|---|---|---:|---:|---:|---:|
| `pressure_low` (24h) | `lightgbm_all` | `f1_max` | 74% (165) | 46% (78) | 0.342 | **1.3** |
| `pressure_low` (24h) | `lightgbm_all` | `detect_90%` | **88%** (165) | **76%** (78) | 0.121 | 5.7 |
| `pressure_low` (24h) | `lightgbm_core_sensor` | `f1_max` | 64% (165) | **59%** (78) | 0.132 | 4.0 |
| `cooling_loss` (24h) | `lightgbm_all` | `detect_80%` | 67% (184) | 39% (85) | **0.438** | **0.9** |
| `cooling_loss` (24h) | `lightgbm_all` | `f1_max` | **76%** (184) | **51%** (85) | 0.316 | **1.7** |
| `cooling_loss` (24h) | `lightgbm_core_sensor` | `detect_80%` | 66% (184) | **62%** (85) | 0.131 | 4.5 |
| `leak` (24h) | `lightgbm_all` | `f1_max` | 50% (26) | 47% (15) | 0.113 | **0.6** |

### 4.7 요구사항정의서(SRS/NFR) 필수 검증 (`10_srs_validation.py`, 검증 정상 FPR 5% 매칭)

요구사항정의서(`FR-04`, `FR-05`, `FR-08`, `BR-04`, `NFR-04`) 기준에 따라 **압력 상·하한 기준 경보 · 다중센서 z값 규칙 · Isolation Forest · 로지스틱 · LightGBM**을 검증 정상 구간 동일 오탐률(FPR 5%)로 맞춘 뒤, **전체 20대 vs `03M02` 제외 19대** 및 **사건 4분류(조기탐지 1h~H 전 / 늦은 감지 0~1h / 미탐 / 관측 부족)**로 비교했습니다.

| 대상 (`H`) | 장비 범위 | 평가가능률 | 모델 | PR-AUC | 조기탐지율(가능대비) | 조기/늦음/미탐/부족 | 초발 조기 | 선행 중앙값 | 정상 FPR(%) | `FA/wk` |
|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|
| `cooling_loss` (24h) | 전체 20대 | 91.6% | 압력 상·하한 기준 | 0.073 | 52.6% | 92/3/80/16 | 43.8% | 11.2h | 18.61% | 4.16 |
| `cooling_loss` (24h) | 전체 20대 | 91.6% | Isolation Forest | 0.091 | 57.7% | 101/7/67/16 | 49.4% | 11.6h | 19.80% | 5.54 |
| `cooling_loss` (24h) | 전체 20대 | 91.6% | LightGBM (순수센서) | 0.226 | 64.6% | 113/4/58/16 | **58.4%** | 13.7h | 15.40% | 4.66 |
| `cooling_loss` (24h) | 전체 20대 | 91.6% | **LightGBM (전체)** | **0.373** | **73.7%** | **129/2/44/16** | 49.4% | 13.4h | **5.21%** | **1.68** |
| `cooling_loss` (24h) | **`03M02` 제외(19대)** | 89.2% | 압력 상·하한 기준 | 0.056 | 41.9% | 52/3/69/15 | 36.8% | 10.3h | 14.30% | 3.45 |
| `cooling_loss` (24h) | **`03M02` 제외(19대)** | 89.2% | Isolation Forest | 0.043 | 41.1% | 51/7/66/15 | 40.8% | 9.2h | 15.49% | 4.86 |
| `cooling_loss` (24h) | **`03M02` 제외(19대)** | 89.2% | LightGBM (순수센서) | 0.076 | 53.2% | 66/4/54/15 | **51.3%** | 11.9h | 10.88% | 3.93 |
| `cooling_loss` (24h) | **`03M02` 제외(19대)** | 89.2% | **LightGBM (전체)** | **0.219** | **62.9%** | **78/2/44/15** | 40.8% | 11.9h | **3.71%** | **1.30** |
| `all_faults` (24h) | **`03M02` 제외(19대)** | 83.2% | 압력 상·하한 기준 | 0.069 | 42.0% | 71/3/95/34 | 46.9% | 13.1h | 17.27% | 4.68 |
| `all_faults` (24h) | **`03M02` 제외(19대)** | 83.2% | LightGBM (순수센서) | 0.142 | **62.1%** | 105/5/59/34 | **60.2%** | 16.3h | 11.14% | 4.26 |
| `all_faults` (24h) | **`03M02` 제외(19대)** | 83.2% | **LightGBM (전체)** | **0.219** | 57.4% | 97/2/70/34 | 38.9% | 13.7h | **4.07%** | **1.64** |
| `leak` (24h) | **`03M02` 제외(19대)** | 86.2% | **LightGBM (전체)** | **0.120** | **80.0%** | **20/0/5/4** | **73.3%** | 15.9h | 7.13% | 2.72 |

- **핵심 검증 결론:** `03M02`를 제외해도 **`LightGBM (전체)`**는 압력 상·하한 기준 경보 대비 **오경보 부담을 1/3 수준(`14.3% → 3.7%`, `3.45 → 1.30회/주`)으로 줄이면서 조기탐지율을 `+21%p`(`41.9% → 62.9%`) 개선**했고, **`LightGBM (순수센서)`**는 초발 조기탐지율에서 전 비교군(압력 기준·다중센서 규칙·Isolation Forest·로지스틱)을 앞섰습니다.

### 4.8 미탐 감소 실험: 2-Track 결합 및 `P1/P2/P3` 3단계 등급 (`11_reduce_misses.py`)

단일 전역 모델(`A`), 장비별 정상 보정(`B`), 전역 2-Track(`C1`: `all` + `core_sensor`), 장비별 보정 2-Track(`C2`)을 비교한 결과, **장비별 개별 보정(`B/C2`)은 10% 검증 기간 드리프트로 오경보가 급증해 역효과**가 났으며, **전역 2-Track 결합(`C1`) + `P1/P2/P3` 3단계 등급**이 미탐을 가장 효과적으로 줄였습니다.

| 대상 (24h) | 장비 범위 | 누적 등급 | 조기탐지율 | **잔여 미탐(건)** | 초발 조기탐지 | 선행 중앙값 | `FA/wk` |
|---|---|---|---:|---:|---:|---:|---:|
| `cooling_loss` | 전체 20대 | `P1` (`all` FPR 5%) | 73.7% | 44 | 49.4% (44/89) | 13.4h | **1.68** |
| `cooling_loss` | 전체 20대 | `P1+P2` (`2-Track` FPR 5%) | 81.7% | **28** (-36%) | 65.2% (58/89) | 13.7h | 3.92 |
| `cooling_loss` | 전체 20대 | **`P1+P2+P3`** (`2-Track` FPR 10%) | **89.7%** | **16** (-64%) | **80.9%** (72/89) | 14.1h | 5.65 |
| `cooling_loss` | `03M02` 제외(19대) | **`P1+P2+P3`** | **85.5%** | **16** (-64%) | **77.6%** (59/76) | 13.9h | 4.97 |
| `all_faults` | 전체 20대 | `P1` → `P1+P2+P3` | 67.0% → **89.1%** | 74 → **21** (-72%) | 45.9% → **82.2%** | 16.3h | 1.98 → 6.05 |
| `pressure_low` | 전체 20대 | `P1` → `P1+P2+P3` | 72.3% → **89.3%** | 42 → **12** (-71%) | 44.9% → **79.5%** | 16.0h | 1.62 → 5.96 |

---

## 5. 핵심 피처 분석 (물리적 해석)

`06_train_by_fault_type.py`의 순수 센서 모델(`type_core_sensor`) 중요도 상위권은 모두 개편된 강건·드리프트·극값·PM 프록시 피처가 차지했습니다.

- **`pressure_low` / `cooling_loss` 핵심 상위 피처:**
  1. `FLOWCOOLFLOWRATE__std_6h` (8.1~8.2%) — 강건 정규화로 회복된 냉각 유량 변동성
  2. `FLOWCOOLFLOWRATE__frac_below_n3_24h` (6.6~7.5%) — 24h 내 유량 `-3σ` 미만 간헐적 micro-drop 비율
  3. `FLOWCOOL_RESIDUAL__min_24h` (5.7~5.9%) — 유량·빔전류 대비 냉각 압력 하한 이탈(배관 압력손실)
  4. `ETCHBEAMCURRENT__drift_6h_vs_7d` (4.8~6.7%) — 7일 기준 대비 빔전류 드리프트(열부하 변화)
  5. `FLOWCOOLPRESSURE__drift_vs_post_reset` (3.6~4.0%) — 마지막 추정 PM(카운터 리셋) 직후 정상 기준선 대비 압력 열화
  6. `etch_hours_last_7d` (3.5~6.5%) — 최근 7일 누적 식각 가동 부하
- **`leak` 핵심 상위 피처:** `etch_hours_last_7d` (6.5%), `FLOWCOOLPRESSURE__mean_24h / mean_6h` (10.2%), `FLOWCOOL_RESIDUAL__min_24h` (4.4%), `FLOWCOOLPRESSURE__drift_vs_post_reset` (4.3%), `IONGAUGEPRESSURE__drift_24h_vs_7d` (4.1%).

---

## 6. 남아 있는 한계 및 권장 운영·후속 전략

### 6.1 데이터 자체의 구조적 한계
1. **`pressure_high` 사전 예지 한계:** 가동 중(`fresh_only`) 센서 기반 PR-AUC가 `0.022~0.034`에 머무릅니다. 직전 24h 기록이 없거나 장기 정지 직후 재가동 순간에 집중되는 특성상, 24h 전 사전 예지보다 **장기 정지 후 재가동 시점의 점검 트리거 및 실시간 FDC 압력 임계 감시**가 적합합니다.
2. **미학습 장비 일반화(`GroupKFold`) 한계:** `pressure_low` `0.077`, `cooling_loss` `0.086`으로 무작위(0.040~0.044)의 약 2배 수준이나, 장비 내 시간 분할(`0.222~0.226`) 대비 낮습니다. 장비마다 고유한 냉각 배관·레시피 특성이 강하므로 **장비별 초기 정상 데이터 확보 후 로컬 보정(fine-tuning 또는 장비별 점수 표준화)**이 필요합니다.
3. **`leak` 단독 검증 표본 부족:** 검증 기간(10%)의 `leak` 사건이 4건뿐이라 단독 모델의 임계값 변동성이 큽니다. 실무에서는 **`cooling_loss`(`pressure_low + leak`) 통합 모델**을 주력으로 운용하는 편이 안정적입니다.

### 6.2 현장 적용 권장 아키텍처 (2-Track 분리)
- **Track A (초발 조기경보 — `core_sensor`):** 고장 이력을 배제한 순수 센서 모델(`cooling_loss` 24~48h)로 아직 고장이 나지 않은 장비의 **초발 이상 징후**를 탐지 (예: `FA/wk 3~4회` 수준에서 초발 50~62% 탐지).
- **Track B (재발·정비 미완료 감시 — `all` / 이력 결합):** 고장 발생 후 재가동된 장비에 대해 `lightgbm_all`(`cooling_loss` 24h, `FA/wk 0.9~1.7회`, 전체 탐지 67~76%)로 **근본 원인이 해결되지 않은 연쇄 재발 위험**을 추적.
- **비가동 구간 처리:** `window_age_minutes > 30분`인 공백 구간은 추론을 억제해 **판단 보류(Standby)**로 표시하고, 장기 정지 후 재가동 시점에는 별도 `pressure_high` 점검 알림을 운용.

### 6.3 후속 고도화 제안
1. **표본 축 전환:** 10분 캘린더 시점 대신 **`Lot` / `runnum` 종료 단위** 집계 및 **가동시간(Operating Hours) 기준 생존분석(Discrete-Time Hazard / CoxPH)** 확장.
2. **검증 확장:** 단일 60/10/30 분할 대신 **Expanding-Window 시계열 교차검증(4~5 fold)**의 Out-of-Fold 점수로 임계값·하이퍼파라미터 결정.
3. **비지도 건강지수 결합:** 장비별 최근 정상 구간 기반 **PCA($T^2$/SPE) 또는 잔차 EWMA/CUSUM 변화점**을 생성해 희귀 고장(`leak`)과 미학습 장비의 일반화 성능 보완.

---

## 7. 주요 산출물 및 재현 명령

### 결과 파일
- 피처 설계 근거: [FEATURE_REFERENCES.md](FEATURE_REFERENCES.md)
- 기준 모델: [metrics.json](../../outputs/all_tools/model_baseline/metrics.json) · [pr_curves.png](../../outputs/all_tools/model_baseline/figures/pr_curves.png)
- 피처 묶음 비교: [comparison.md](../../outputs/all_tools/model_comparison/comparison.md) · [pr_auc_by_feature_group.png](../../outputs/all_tools/model_comparison/figures/pr_auc_by_feature_group.png)
- 고장 유형·초발·`GroupKFold` 비교: [comparison.md](../../outputs/all_tools/model_by_fault_type/comparison.md) · [pr_auc_by_fault_type.png](../../outputs/all_tools/model_by_fault_type/figures/pr_auc_by_fault_type.png)
- 라벨 구간 비교: [comparison.md](../../outputs/all_tools/label_window_comparison/comparison.md) · [lift_by_label_window.png](../../outputs/all_tools/label_window_comparison/figures/lift_by_label_window.png)
- 모델 8종 비교: [comparison.md](../../outputs/all_tools/model_zoo/comparison.md) · [lift_by_model.png](../../outputs/all_tools/model_zoo/figures/lift_by_model.png)
- 목표 탐지율별 임계값: [comparison.md](../../outputs/all_tools/recall_targets/comparison.md)
- 요구사항정의서(SRS/NFR) 검증 (`03M02` 제외 · 기준경보/Isolation Forest · 사건 4분류): [comparison.md](../../outputs/all_tools/srs_validation/comparison.md) · [srs_early_detection_fpr5.png](../../outputs/all_tools/srs_validation/figures/srs_early_detection_fpr5.png) · [excl_03m02_pr_auc.png](../../outputs/all_tools/srs_validation/figures/excl_03m02_pr_auc.png)
- 미탐 감소 실험 (2-Track + `P1/P2/P3` 3단계 등급): [comparison.md](../../outputs/all_tools/miss_reduction/comparison.md) · [miss_reduction_strategies.png](../../outputs/all_tools/miss_reduction/figures/miss_reduction_strategies.png) · [tier_p1_p2_p3_capture.png](../../outputs/all_tools/miss_reduction/figures/tier_p1_p2_p3_capture.png)

### 전체 파이프라인 재현
```powershell
python ml/scripts/03_build_features.py
python ml/scripts/04_train_baseline.py
python ml/scripts/05_compare_feature_groups.py
python ml/scripts/06_train_by_fault_type.py
python ml/scripts/07_compare_label_windows.py
python ml/scripts/08_compare_models.py
python ml/scripts/09_recall_targets.py
```
