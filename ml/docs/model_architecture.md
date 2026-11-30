# 모델 아키텍처 및 학습·운영 파이프라인 다이어그램

> **기준 모델**: `Final_D0_unweighted` (`D0` 18피처 = 이력 8 + 10분 센서 10, 불균형처리 `none`, 4초 HF·Stage 2·DL 제외)
> **연계 문서**: [model_review_report.md](model_review_report.md) · [db_handoff_model.md](db_handoff_model.md)

---

## 1. 실시간/10분 운영 서빙 및 DB 연동 아키텍처 (Mermaid)

```mermaid
flowchart LR
    subgraph INPUT["1. 원천 데이터 입력 (20대 장비)"]
        RAW["원천 4초 텔레메트리 (최소 13컬럼)\n키·맥락 5: Tool, time, shutter, recipe, step\n물리센서 5: PBN, RotAngle, Pressure, Flow, IonGauge\nPM카운터 3: Src, Aux, Aux2"]
        FAULT["고장 이력 테이블 (fault_events)\n3유형: pressure_low, leak, pressure_high\n1h 연타 및 식각 20분 미만 병합"]
    end

    subgraph FEAT["2. 10분 집계 및 폴드별 3전처리기 D0 18피처 생성 (features.py / streaming.py)"]
        AGG["폴드별 3개 FeaturePreprocessor (ref 0.40 / 0.475 / 0.55 필수)\n(recipe, step) -> recipe -> tool 계층 강건 정규화 (단일 복제 금지)\n신선도 게이트: window_age <= 30분 (fresh) · 재시작 24h 워밍업 검증"]
        F18["폴드별 D0 18피처 벡터 x 3\n고장 이력 8개 + 10분 센서·PM 10개\n(4초 HF 및 FLOWCOOL_RESIDUAL 제외)"]
    end

    subgraph ENS["3. 3-GBDT x 3폴드 앙상블 (model.py, 총 18모델, 무가중)"]
        P1M["P1 (6h) 9모델\nLGB 3 + XGB 3 (iteration_range) + Cat 3"]
        P2M["P2 (24h) 9모델\nLGB 3 + XGB 3 (iteration_range) + Cat 3"]
        LOGIT["폴드 가중 평균 b=[0.25, 0.35, 0.40]\n패밀리 로짓 가중 결합\nsigmoid(sum a_f * logit(sum b_k * p_fk))"]
    end

    subgraph OPS["4. 임계값 및 통합 운영 상태머신 (alarm.py)"]
        THR["55~70% OOS 보정 임계값 (기본 FA 1.5)\nP1(6h) >= 0.180233 (0.8 FA/wk)\nP2(24h) >= 0.273669 (1.5 FA/wk)"]
        SM["운영 상태머신 (alarm_state 영속)\nt <= last_ts 멱등 skip (되감기 금지) + 24h 워밍업 게이트\nfresh + 2연속 디바운스(20분) + 12h 쿨다운 + P1 승격"]
    end

    subgraph DIAG["5. 경보 발령 및 원인 진단 (explain.py)"]
        ALM["경보 발령 3등급 (전역 bigint alarm_id + parent_alarm_id)\nP1_new / P2_new / P1_escalation\nactive 만료: t + 12h"]
        SHAP["온디맨드 근사 앙상블 TreeSHAP\n해당 P1/P2 9모델 합산 (경계 일치 98.2%)\n이력 75.4% / 센서 24.6% (음수 포함)\n6개 설비 부위 및 권장 조치 매핑"]
    end

    subgraph PH["별도 규칙 분기: 고압 (pressure_high, 6h)"]
        PHIN["정지 공백(last_gap_hours)\n재가동 경과(hours_since_restart)\n직전 고압 경과(hours_since_fault_pressure_high)"]
        PHR["운영 규칙 R2 / R4 판정\nR2: 12h+ 정지 후 재가동 2h 이내\nR4: R2 OR 최근 24h 고압 재발\n(R3/R5 참고용 제외)"]
    end

    subgraph DB["6. DB 적재 테이블"]
        DB_PRED["predictions\n(10분 P1/P2 확률·로짓, is_fresh, R2/R4)"]
        DB_STATE["alarm_state\n(디바운스 카운터, active 만료)"]
        DB_ALM["alarms\n(발령 ID, 등급, 만료, ops_status)"]
        DB_CAUSE["alarm_causes\n(SHAP 부위·피처·기여도·조치)"]
        DB_META["model_registry / feature_subsystem_mapping\nevaluation_metrics / maintenance_feedback"]
    end

    subgraph OFF["비활성 / 폐기 모듈"]
        S2["Stage 2 (저압 vs 누출 분해): 비활성 고정\n4초 HF / SMOTE / 지도·자기지도 DL: 폐기"]
    end

    RAW --> AGG
    FAULT --> AGG
    AGG --> F18
    F18 --> P1M
    F18 --> P2M
    P1M --> LOGIT
    P2M --> LOGIT
    LOGIT --> THR
    LOGIT -. "매 10분 적재" .-> DB_PRED
    THR --> SM
    SM <--> DB_STATE
    SM --> ALM
    ALM --> SHAP
    ALM --> DB_ALM
    SHAP --> DB_CAUSE

    RAW -. "식각 공백·재가동" .-> PHIN
    FAULT -. "고압 이력" .-> PHIN
    PHIN --> PHR
    PHR --> DB_PRED
    PHR --> DB_ALM

    DB_META -. "모델·매핑 참조" .-> ENS
    DB_META -. "부위·조치 참조" .-> SHAP
```

### 렌더링 이미지 (`ml/docs/figures/model_architecture.png`)

![모델 아키텍처 다이어그램](figures/model_architecture.png)

---

## 2. 누수 차단 학습 · 튜닝 · 보정 · 평가 파이프라인 (Mermaid)

```mermaid
flowchart LR
    subgraph SPLIT["장비별 시간순 4분할 (20대, 경계 72h Purge + 미래 라벨 NaN 절단)"]
        S1["0 ~ 40%\n피처 순위 확정 (GroupKFold -> D0 18p)\nFold 1 학습 및 ref<=0.40 재적합"]
        S2["40 ~ 55% (튜닝 전용)\nFold 1 ES (40~47.5%) / Fold 2 ES (47.5~55%)\nfam_weights 및 Fold 3 고정 트리수 잠금"]
        S3["55 ~ 70% (보정 전용, 미노출 OOS)\nFold 3 학습(0~55%, ES 없음) 포함 3폴드 결합\nOperationalFAEvaluator로 P1/P2 임계값 확정"]
        S4["70 ~ 100% (최종 1회 테스트)\n20대 & 03M02 제외 19대 평가\n장비 클러스터 95% CI (B=2,000)\n근사 TreeSHAP 전수 정합성 검증"]
    end

    S1 --> S2 --> S3 --> S4
```

### 렌더링 이미지 (`ml/docs/figures/training_pipeline.png`)

![학습·검증 파이프라인 다이어그램](figures/training_pipeline.png)

---

## 3. 운영 상태머신 전이 흐름 (`P1/P2` 통합 + 멱등성·워밍업·승격, `alarm.py` / `streaming.py`)

```mermaid
flowchart TD
    START["10분 체크포인트 t 입력 (is_fresh, p1_prob, p2_prob)"] --> IDEM{"t <= last_checkpoint_ts?"}
    IDEM -- "예 (중복/역순)" --> SKIP["skip (상태·버퍼·alarm_id 미변경, 되감기 금지)"]
    IDEM -- "아니오" --> WARM{"재시작 후 24h 센서 이력\n워밍업 완료(warmup_ready)?"}
    WARM -- "아니오" --> WBLK["발령 및 상태머신 전이 차단\n(warmup_incomplete, 예측만 기록)"]
    WARM -- "예" --> CHK{"is_fresh == True\nAND 연속 격자 <= 15분?"}
    CHK -- "아니오" --> RST["p1_consec = 0, p2_consec = 0\n발령 없음 (판단 보류)"]
    CHK -- "예" --> DEB["연속 카운터 갱신\ndeb_p1 = (p1_consec >= 2)\ndeb_p2 = (p2_consec >= 2)"]
    DEB --> P1CHK{"deb_p1 == True?"}
    P1CHK -- "예" --> P1CD{"t < p1_active_until?"}
    P1CD -- "예 (P1 쿨다운 중)" --> SUP1["재알림 억제"]
    P1CD -- "아니오" --> P2CD1{"t < p2_active_until?"}
    P2CD1 -- "예 (P2 쿨다운 중)" --> ESC["P1_escalation 긴급 승격 발령 (전역 bigint alarm_id, parent_alarm_id 연계)\np1_until = t + 12h, p2_until = max(p2_until, t + 12h)\nTreeSHAP(P1 9모델) 생성"]
    P2CD1 -- "아니오" --> P1NEW["P1_new 신규 긴급 발령 (전역 bigint alarm_id)\np1_until = t + 12h, p2_until = t + 12h\nTreeSHAP(P1 9모델) 생성"]
    P1CHK -- "아니오" --> P2CHK{"deb_p2 == True?"}
    P2CHK -- "아니오" --> NOOP["발령 없음"]
    P2CHK -- "예" --> P2CD2{"t < p2_active_until?"}
    P2CD2 -- "예 (P2/P1 쿨다운 중)" --> SUP2["재알림 억제"]
    P2CD2 -- "아니오" --> P2NEW["P2_new 신규 예방 발령 (전역 bigint alarm_id)\np2_until = t + 12h\nTreeSHAP(P2 9모델) 생성"]
```
