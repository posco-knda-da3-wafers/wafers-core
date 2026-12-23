# 🏭wafers-core
> **이온밀 식각 장비 냉각 고장 조기경보** — 고장 3시간·12시간 전에 경보를 울리고, 점검할 설비 부위까지 짚어 주는 예지보전 프로젝트의 **백엔드 레포지토리**

**ML 모델 학습 · 추론**, **재학습 · 승격 · 릴리스 파이프라인(MLOps)**, **FastAPI**, **PostgreSQL 스키마**, **CI/CD(GitHub Actions → EC2)**


| 한눈에 보기 | |
|---|---|
| 데이터 | 장비 `20대` · 4초 센서 기록 `8,218만 행` → 10분 판단 시점 `126만 행` · 냉각 고장 `966건` |
| 핵심 성과 | 시험 구간 고장 `73.1%`를 미리 탐지 · 오경보 `주 1.68회`/장비 · 경보 선행시간 중앙값 `5.65시간` |
| 운영 연결 | 18개 모델 앙상블 → FastAPI · PostgreSQL · AWS EC2 배포 · 승격 게이트를 거치는 주기 재학습(MLOps) |

**🔗 [프로젝트 소개(팀 프로필)](https://github.com/posco-knda-da3-wafers) · [wafers-dashboard(운영 화면)](https://github.com/posco-knda-da3-wafers/wafers-dashboard)**

> 처음이라면 **[개발 환경 세팅 매뉴얼](docs/SETUP.md)** 부터 따라 하세요 (git clone → 가상환경 → Docker → API 테스트)



## 🎯문제 정의

반도체 라인은 장비 한 대가 멈추면 후공정이 줄줄이 대기합니다. 이온밀 식각 장비는 냉각이 멈추면 비상 정지하고, 지금은 고장이 난 뒤에야 원인을 찾습니다.

| 공개 데이터(장비 20대)로 본 냉각 고장 | 값 |
|---|---|
| 냉각 고장 사건 (센서 기간 내) | `966건` |
| 고장 후 24시간 안에 다시 고장 | 약 `41%` |
| 장비 1대(03M02)에 몰린 비중 | `34%` (328건/966건) |

- **목표** — 고장 12시간 전 예방 경보 · 3시간 전 긴급 경보와 함께 **먼저 점검할 부위**까지 안내해 갑작스러운 정지를 계획 점검으로 전환
- **운영 기준** — 현업 공정 엔지니어 인터뷰(12/7) 피드백을 반영해 예측 창을 6h·24h → **3h·12h**로 줄이고, 오경보 허용치를 주 1.5회 → **주 2.0회**로 조정
- **공식 KPI** — 관측 재현율 `73.1%` · F2 `0.629` · 오경보 `≤ 2.0회/주`(실측 1.68) · 출동 `≤ 5회/일`(실측 4.29) · 선행시간 중앙값 `5.65h`

## ✅무엇을 예측하나

이온밀 식각장비의 **FlowCool 냉각 시스템 고장**(저압 `pressure_low`, 누출 `leak`)을 장비 센서와 운전 이력을 기반으로 미리 알림

| 경보 | 시점 | 의미 |
|---|---|---|
| **P1 긴급** | 고장 3시간 전 | 즉시 점검 |
| **P2 예방** | 고장 12시간 전 | 다음 정비 시점에 점검 계획 |

- **고장 예측 모델** — **LightGBM · XGBoost · CatBoost** × 시간순 `3폴드` = `18개` 모델 `앙상블`, 입력 피처 18개
- **원인 진단** — `TreeSHAP` 기여도를 6개 설비 부위로 묶어 경보마다 **점검 부위 · 권장 조치** 제시
- 과압(`pressure_high`)은 모델 대신 결정론적 규칙(R2/R4)으로 처리

## 📊데이터 · 전처리

- **출처** — PHM Society **PHM 2018 Data Challenge** 이온밀 식각 장비 `20대`(**01M01 ~ 10M02**), 장비당 `338 ~ 489일`, 약 `4초` 주기 센서 기록
- **사건 정제** — 동일 유형 1시간 병합 `1,091건` → 무가동 연타 병합 `968건` → 센서 기간 내 분석 대상 `966건`
- **분할** — 장비별·시간순으로 학습 0 ~ 40% · 튜닝 40 ~ 55% · 임계값 보정 55 ~ 70% · **평가 70 ~ 100%** (구간 사이 72시간 purge)
- **레포에 넣지 않음** — 원천 데이터(`ml/data/interim/`)와 모델·산출물(`outputs/`)은 `.gitignore` 대상
  - 원천 데이터 : GitHub Release `mlops-data-v1`
  - 모델 묶음 : GitHub Release `model-cooling_3h12h_v1.0`
- **대용량 처리** — 4초 원천을 장비별 parquet 20개로 나눠 저장하고 장비 단위로 필요한 열만 읽음 → 10분 판단 시점으로 피처 집계 → 폴드별 18피처를 parquet 캐시로 저장해 평가·추론·재학습에서 재사용
- 시각은 익명화된 정수 초이며, DB에서는 `phm_ts(sec)`로 표시용 시각(시계열)으로 변환 — [DB 안내](db/README.md#시간-규약-phm_ts) 참고

**1. 데이터 흐름**

| 단계 | 규모 | 내용 |
|---|---|---|
| 4초 원본 | `82,189,440행` | 장비 20대 센서 기록 |
| 10분 판단 시점 | `1,261,702행` | 이 중 최근 30분 안에 식각 기록이 있는 `57.4%`만 판단, 나머지는 판단 보류 |
| 최종 피처 | `18개` | 고장 이력 8 + 센서·정비 10 |
| 경보 | P1 3h · P2 12h | 10분 간격 2회 연속 임계값 초과 시 발령, 12시간 재알림 억제 |

**2. 전처리 원칙**

| 문제 | 관찰 | 처리 |
|---|---|---|
| 결측 · 중복 | 센서 결측 `0건`, 완전 중복 `5,470행` | `완전 중복만 제거`, 같은 시각의 서로 다른 값은 임의로 평균하지 않음 |
| 기록 공백 | 30분 이상 공백 `36,380회`, 최장 `264.6시간` (판단 시점의 `42.6%`) | `보간하지 않음` — 없는 패턴이 생겨 오경보가 늘어나므로 판단 보류 |
| 이상치 | 압력 스파이크 `14대`, 일반 표준편차가 강건 척도의 최대 `59.8배` | `삭제하지 않음` — 고장 전조일 수 있어 보존, 레시피×스텝 → 레시피 → 장비 순서의 중앙값·IQR 기준으로 정규화 |
| 운전 상태 | 셔터가 닫히면 냉각 압력·유량이 계단처럼 급락 (**정상 대기 동작**) | 셔터가 열린 식각 구간(`61%`)만 분석 |

## 🔍EDA · 가설 검증

행 단위 수치만 보지 않고 **장비 단위로 다시 검증**해 과대해석을 막았고, 관찰을 인과로 해석하지 않았습니다.

| 가설 | 관찰 | 판정 → 설계 반영 |
|---|---|---|
| 1. 운전 조건마다 정상 기준이 다르다 | 20대 모두 식각·대기 분포 차이 | 확인 → 조건별 강건 정규화, 식각 구간만 사용 |
| 2. 고장 전 유량 이탈 전조가 있다 | 행 기준 평소의 `6.13배`, 장비 동일가중 검정 `p=.120` | 공통 전조 미확정 → 단일 전조 규칙 대신 다변량 모델 |
| 3. 고장 유형별 관측 패턴이 다르다 | 고압 고장의 `36.4%`가 정지·기록 공백 중 발생 | 확인 → 고압은 재가동 점검 규칙(R2/R4)으로 분리, 저압·누출은 냉각손실로 통합 |
| 4. 고장이 재발로 몰린다 | 고장 후 72시간 내 재고장 `66.5%`, 추정 정비 직후/후반 발생률 비 `0.91` [0.34, 1.29] | 재발 뚜렷 · 정비 효과 미확정 → 고장 이력 피처 사용 |
| 5. 장비별로 고장이 편중된다 | 03M02 1대가 `34.0%` | 확인 → 성능은 20대·19대(03M02 제외)를 항상 함께 공개 |

→ 공통 전조는 확정하지 못했지만 재발과 장비 차이는 뚜렷해, 목표를 **`재발 감시와 점검 우선순위 지원`** 으로 설정

## 🧩18피처

| 묶음 | 개수 | 피처 |
|---|---|---|
| 고장 이력 | 8 | 직전 고장 경과시간(전체·저압·고압·누출·냉각손실 + 로그 변환), 최근 24시간·7일 고장 횟수 |
| 센서 변동 · 이탈 | 5 | PBN 가스 6시간·최근 100행 변동성, 회전각·냉각유량 6시간 변동성, 진공 -3σ 하회 비율(24시간) |
| 정비 · 부하 · 압력 | 5 | 소스 리셋 후 경과시간·누적 식각시간, 보조전원1·2 리셋 후 경과시간, 냉각압력 정비기준 드리프트 |

- 모든 피처는 예측 시점 **이전** 고장·센서만 사용 · 카운터 리셋은 추정 정비 시점
- 후보 `236개`에서 `18개`로 축소 — 적중률 `+5.4%p`, 오경보 주 `0.29회` 감소 (6h·24h 기준선 시기 비교)
- 피처 이름 전체는 [모델 검토 보고서](ml/docs/model_review_report.md) 3장 참고

## 🤖모델 선택

정해진 오경보 기준 안에서 **놓치는 고장을 줄이는 구성**을 찾기 위해 14차례 실험(채택 5 · 기각 6 · 보류 3)을 거쳤습니다.

- **트리 부스팅 3종 결합** — 후보별 PR-AUC(19대): 트리 부스팅 `0.239 ~ 0.246` > 지도 딥러닝 `0.160 ~ 0.172` > 비지도 이상탐지 `0.042 ~ 0.052`
- **무가중 학습** — SMOTE·클래스 가중치는 확률을 부풀려 탐지율이 `70.3% → 60.6%`로 하락
- **하이퍼파라미터 고정** — 66개 조합 비교, 규제를 풀면 탐지율 `10.6%p` 하락(과적합)
- **로짓 블렌딩** — 3폴드(가중치 0.25 / 0.35 / 0.40) 확률을 모델별로 합친 뒤 3종을 로짓 공간에서 가중 결합
  - 한 모델이 99%, 다른 모델이 50%로 판단하면 단순 평균은 `74.5%`, 로짓 블렌딩은 `90.9%` → **강한 경고를 깎지 않음**
  - 18개 모델 전체 약 `3.5MB` · GPU 없이 CPU 1대에서 추론

<details>
<summary><b>검토했지만 채택하지 않은 방법</b></summary>

| 시도 | 결과 (19대 PR-AUC 기준) | 결정 |
|---|---|---|
| 지도 시퀀스 딥러닝 (Res1DCNN, GRU·LSTM + Attention) | 0.160~0.172 → GBDT(0.239 ~ 0.246)보다 크게 낮고, 앙상블에 더해도 하락 | 폐기 |
| 비지도 이상탐지 5종 (PCA, IF, AE, GMM, KMeans) | 0.042 ~ 0.052 → 단독으로 실용 불가, 결합 시에도 하락 | 폐기 |
| 4초 고주파 피처 · 236개 대형 피처셋 | 18피처(D0)가 236피처와 동등 이상 | 18피처 채택 |
| SMOTE · class weight | 확률이 왜곡돼 고장 커버율 급락 | 무가중 채택 |
| 자기지도 오토인코더 피처 | 커버율 변화 없음, PR-AUC 유의 하락 | 폐기 |
| 첫 고장 전용 모델 | 오경보 주 5.7회로 당시 기준(주 1.5회)의 약 4배 | 폐기 |
| 상하한 규칙과 OR 결합 | 놓친 고장 52 → 29건이지만 오경보 주 1.07 → 3.21회 | 폐기 |

- 비교 실험은 설계 단계(6h·24h 예측 구간)에서 수행했고 확정된 구조를 3h·12h로 재학습

</details>

## ⭐결과 요약

- 시험 구간(데이터 70~100%, 약 4.5개월) · **오경보 2회/주 이하** 운영 기준에서 측정한 결과
- 운영 모델 `cooling_3h12h_v1.0`

| 지표 | 20대 전체 | 03M02 제외 19대 |
|---|---|---|
| 재현율 (고장을 미리 잡은 비율) | **73.1%** (125/171) | 63.3% (76/120) |
| F2 | **0.629** | 0.534 |
| 오경보 / 장비·주 | **1.68** | 1.58 |
| 리드타임 중앙값 | **5.65시간** | 6.09시간 |

- **사건 · 출동 단위로 평가** — 10분 시점 단위로 세면 정상 시점이 수십만 건이라 정확도가 부풀려지므로, 실제로 잡은 고장 수와 실제 출동 수로 계산
  - 사건 기준: 관측 고장 171건 중 탐지(TP) `125건` · 놓침(FN) `46건`
  - 출동 기준: 총 출동 565건 중 적중 `165건` · 비적중(FP) `400건`
- **`F2를 쓰는 이유`** — 고장을 놓치는 비용(`미탐`)이 헛출동(`오탐`)보다 크므로 `재현율`에 가중을 두는 F2 score 사용 (F2 = 5·P·R / (4P + R), P: 출동 적중률, R: 고장 재현율)
- 시험 구간 고장의 `29.8%`(51/171)가 03M02 한 대에 몰려 있어, 이 장비를 뺀 19대 지표를 항상 함께 확인
- 95% 신뢰구간은 장비 단위 cluster bootstrap(B=2,000)으로 계산 — 예: 20대 재현율 73.1% [43.6, 87.2] · 지표 정의는 [모델 검토 보고서](ml/docs/model_review_report.md) 참고

**1. 경보가 확보한 시간** (관측 고장 171건 기준)

| 고장 전 경보 시점 | 1시간 이상 | 3시간 이상 | 6시간 이상 | 9시간 이상 |
|---|---:|---:|---:|---:|
| 비율 | `73.1%` | 52.0% | 35.1% | 24.0% |

**2. 운영점 선택** — 재학습 없이 임계값만 바꿔 현장 출동 허용량에 맞출 수 있음

| 목표 오경보/주 | 재현율 | 출동/일 |
|---:|---:|---:|
| 1.0 | 59.6% | 2.37 |
| 1.5 | 69.6% | 3.45 |
| **2.0 (기본)** | **73.1%** | **4.29** |
| 2.5 | 76.0% | 5.11 |

**3. 베이스라인 비교** 

| 방식 | F2 (20대) | F2 (19대) |
|---|---:|---:|
| 무작위 경보 | 0.099 | 0.091 |
| 압력·유량 상하한 규칙 | 0.242 | 0.226 |
| 논문 구조 재현 (6시간 시퀀스 LSTM) | 0.374 | 0.212 |
| **최종 모델 (통합 경보)** | **0.629** | **0.534** |

- 논문 구조 대비 놓친 고장 53건 vs 89건 → `p=.033`(유의) · 단순 상하한 대비는 `p=.110`으로 **우위를 단정하지 않음**

## ⚠️한계와 향후 과제

| 한계 | 내용 |
|---|---|
| 고장 이력 의존 | 경보 근거의 약 `75%`가 고장 이력 피처(3h·12h 운영 모델 74.8%) — 화면에 강조된 부위는 `'먼저 점검할 곳'` 안내이며 원인 확정이 아님 |
| 첫 고장 탐지 | 놓친 고장 46건 중 `44건(95.7%)`이 직전 고장과 떨어진 처음 발생한 고장 — 정비·부품 교체 기록이 없어 센서만으로 구분하기 어려움 |
| 반복 비교 | 같은 시험 구간(70~100%)으로 후보·운영점을 여러 번 비교 → '확증'이 아닌 '관찰'로 표기, 새 기간의 독립 검증 필요 |
| 통계적 불확실성 | 시험 고장 171건으로 신뢰구간이 넓음, 단순 상하한 대비 우위는 비유의(`p=.110`) |
| 시뮬레이션 기반 | 실시간 수집 대신 기록 데이터 재생으로 운영 재현, 비용 절감 추정(55%)은 **'놓친 고장 1건 = 점검 20회 비용'** 가정에 따른 값 |

- **향후 과제** — 실시간 센서 데이터 수집 · 실제 정비 기록 연동 · 새 기간 전향 검증 · 셔터 열림 직후 0~60초 과도응답 분석 · XGBoost 깊이3 재검증 · 경보 확인·조치 기록의 DB 저장 연동 · 인증 API

## 🔁MLOps 운영 결과
- 실시간 데이터 수집 한계로 인해 기록된 데이터를 시간순으로 공개하는 **재생(replay) 시뮬레이션**으로 운영을 재현
- 데이터 시간 10%씩(장비당 약 6주) **2회** 재학습
- 승격 게이트 (**5개 모두 통과**해야 승격)


    |번호|조건|
    |--|--|
    |1| 오경보 예산 `주 2.0회 이하` (20대·19대 모두)|
    |2| 20대 재현율·F2 하락 `없음`|
    |3| 19대 재현율·F2 하락 `없음`|
    |4| 릴리스 `무결성` 검증|
    |5| 평가 구간 고장 `30건 이상`|

- 결과

    | 후보 | 학습 / 평가 구간 | 20대 재현율 | 20대 F2 | 오경보/주 | 판정 |
    |---|---|---|---|---|---|
    | v1.1 | 80% / 80 ~ 90% | 64.0% → 64.0% | 0.489 → 0.492 | 2.12 → 1.95 | ❌ 19대 F2 하락 (0.347 → 0.346) |
    | v1.2 | 90% / 90 ~ 100% | 65.8% → 63.4% | 0.533 → 0.526 | 1.07 → 0.90 | ❌ 20대·19대 재현율·F2 하락 |

    → 후보 v1.1과 v1.2는 **모두 승격 게이트에서 거절**되어 v1.0을 `유지`, 오경보는 줄었지만 재현율·F2가 근소하게 떨어졌고, 게이트는 0.001의 하락도 막아 **나빠진 모델이 운영에 반영되지 않도록** 구현

- 게이트 조건과 운영 흐름은 [MLOps 안내](ml/mlops/README.md) 참고

## ⚙️빠른 시작

- 전제 — Windows + Docker Desktop + Conda 환경 · 명령은 **저장소 루트(`wafers-core/`)** 에서 실행

    ### 1. 환경 준비
    ```powershell
    conda env create -f environment.yml   # Python 3.12 환경 'wafers' + requirements.txt 설치
    conda activate wafers
    copy .env.example .env                # DB 비밀번호·포트 설정 (커밋 금지)
    ```

    ### 2. API + DB 실행
    ```powershell
    docker compose up -d --build
    curl.exe http://localhost:8000/health/db   # 결과 : {"status":"ok","database":"connected"}
    ```
    - 처음 띄운 DB는 테이블만 있고 데이터가 비어 있어 `/api/tools` · `/api/fleet/summary` · `/api/v1/ops/kpi`는 `503 "predictions 데이터가 없습니다"`로 응답 (오류가 아닌 정상 상태)
    - 예측·경보를 조회하려면 모델 릴리스를 적재 → [SETUP 4-1](docs/SETUP.md#4-1-모델-버전-데이터-적재)을 따르면 릴리스 생성·적재까지 **약 6분** 소요 (원천 데이터 다운로드 시간 별도)

    ### 3. 모델 학습·평가·추론
    원천 데이터는 GitHub Release `mlops-data-v1`, 모델 묶음은 `model-cooling_3h12h_v1.0`에서 다운로드 가능 — [ML 안내](ml/README.md#설치-3단계) 참고
    ```powershell
    gh release download mlops-data-v1 --dir ml/data/interim   # 원천 데이터 22개 파일 (약 1.6GB, gh 로그인 필요)

    python ml/scripts/01_train.py              # 18모델 학습 (약 5분, 모델 묶음을 받았으면 생략)
    python ml/scripts/02_evaluate.py --with-ci # 시험 구간 성능 + 95% CI (약 30초)
    python ml/scripts/03_predict.py --fold-cache-dir outputs/fold_cache --out-dir outputs/inference_run   # 약 40초
    python ml/scripts/04_export_for_db.py --out-dir outputs/db_export   # 약 20초
    ```

    ### 4. 테스트
    ```powershell
    python -m pytest -q ml/tests   # ML·MLOps 단위 테스트 (오프라인)
    python -m pytest -q api/tests  # 적재기·전환 API (DB 통합 테스트 7건은 아래 주소가 없으면 생략)

    # DB 통합 테스트까지 실행 — 2단계 DB가 떠 있는 상태에서 .env의 계정·포트로 지정 (임시 DB를 만들고 끝나면 삭제)
    $env:WAFERS_TEST_DATABASE_URL="postgresql://<POSTGRES_USER>:<POSTGRES_PASSWORD>@127.0.0.1:<DB_PORT>/<POSTGRES_DB>"
    python -m pytest -q api/tests
    ```


## 📖API 요약

- Swagger DOCS — `http://localhost:8000/docs`

    | 메서드 /경로 | 용도 |
    |---|---|
    | `GET /health`, `GET /health/db` | 서버·DB 상태 |
    | `GET /api/tools`, `GET /api/tools/{tool_id}/predictions` | 장비 목록·위험도, 장비별 예측 결과 |
    | `GET /api/fleet/summary` | 전체 장비 요약 |
    | `GET /api/alarms/{alarm_id}` | 경보 상세 + 원인(설비 부위·권장 조치) |
    | `GET/POST/PUT/DELETE /api/maintenance-logs` | 조치 기록 |
    | `GET /api/v1/models`, `GET /api/v1/ops/kpi` | 모델 버전 목록·판정, 운영 KPI |
    | `POST /api/v1/models/{version}/activate` | 모델 버전 전환·롤백 (제어 토큰 필요) |

    → 예측·경보 조회는 각 시각에 운영 중이던 버전의 값만 이어 붙여서 출력 — [운영 이력 합성](docs/MLOPS_RELEASE.md) 참고

## 💾DB 구조
- `PostgreSQL 16` · 테이블 `12개` 스키마 → `db/sql/*.sql`이 DB 컨테이너 첫 기동 시 순서대로(001~010) 만들고 모델 버전별 데이터는 릴리스 적재기(`api/app/jobs/load_release.py`)가 적재
[![WAFERS ERD](https://github.com/posco-knda-da3-wafers/.github/raw/main/profile/assets/erd.png)](https://github.com/posco-knda-da3-wafers/.github/raw/main/profile/assets/erd.png)


| 구분 | 테이블 | 내용 |
|---|---|---|
| 마스터 데이터 | `tools` / `faults` | 설비 20대(`01M01` ~ `10M02`) / 고장 이력 |
| 모델 레지스트리 | `models` | 버전별 임계값·지표·게이트 판정·재학습 사유·상태 |
| | `model_deployments` | 설비별 활성 버전 구간 `[from_sec, to_sec)` — 운영 이력 |
| | `model_events` | 등록·적재·판정·전환·롤백 감사 이력 (추가만) |
| 버전별 결과 (릴리스 적재) | `predictions` | 10분 체크포인트별 P1·P2 확률, 고압 규칙 발동 여부 |
| | `alarms` / `alarm_causes` | 발령 경보(승격 시 부모 경보 연결) / 경보별 피처 기여도·점검 부위·권장 조치 |
| | `alarm_state` | 설비별 경보 상태머신 스냅샷 (연속 카운터·쿨다운) |
| | `feature_subsystem_mapping` | 18피처 → 6개 설비 부위·권장 조치 매핑 |
| 현장 기록 | `users` / `maintenance_records` | 사용자 / 조치 기록 (경보와 연결 가능) |

- 설비 참조는 모두 `tools.tool_id`(장비 코드)를 FK로 참조
- `predictions`의 PK는 `(model_version, tool_id, checkpoint_sec)` — 여러 버전의 결과를 함께 보관
- `model_deployments`는 같은 설비에서 구간이 겹칠 수 없어(EXCLUDE 제약) **한 시각에 설비당 활성 버전은 하나** → API는 이 표와 join해 각 시각의 활성 버전 값만 이어 붙임
- `models.status = 'active'`는 하나만 허용
- `*_ts` 컬럼은 익명 정수 초(`*_sec`)를 `phm_ts()`로 시계열 데이터로 바꾼 변환 컬럼

## 🗂️폴더 구조

<details>
<summary><b>전체 폴더 구조 펼치기</b></summary>

```
wafers-core/
├── api/                                 ← FastAPI 서버 (Docker 컨테이너 wafers-api)
│   ├── Dockerfile                       ← API 이미지 빌드 정의
│   ├── requirements.txt                 ← API 실행용 최소 의존성 (API 패키지 버전은 여기서만 관리)
│   ├── app/
│   │   ├── main.py                      ← 앱 진입점: 라우터 등록, /health · /health/db
│   │   ├── database.py                  ← SQLAlchemy 엔진·세션
│   │   ├── schemas.py                   ← 요청·응답 Pydantic 모델
│   │   ├── composition.py               ← 운영 이력 합성 SQL (각 시각에 활성이던 버전의 행만 선택)
│   │   ├── fleet_state.py               ← 재생 기준 시각(as_of)·설비별 상태 판정 (summary·tools 공용)
│   │   ├── inflight.py                  ← 동시 처리 상한 ASGI 미들웨어 (동시 접속 교착 방지)
│   │   ├── routers/
│   │   │   ├── tools.py                 ← /api/tools: 장비 목록·위험도, 장비별 예측 시계열
│   │   │   ├── fleet.py                 ← /api/fleet/summary: 전체 장비 상태 집계
│   │   │   ├── alarms.py                ← /api/alarms/{id}: 경보 상세 + 원인
│   │   │   ├── maintenance.py           ← /api/maintenance-logs: 조치 기록 조회·작성·수정·삭제
│   │   │   └── mlops.py                 ← /api/v1: 모델 버전 목록·운영 KPI·버전 전환/롤백
│   │   └── jobs/
│   │       └── load_release.py          ← 릴리스 적재기: SHA256 검증 → 한 트랜잭션으로 DB 적재
│   └── tests/
│       ├── test_inflight.py             ← 동시 처리 상한 미들웨어 (DB 불필요)
│       ├── test_load_release.py         ← 적재기 검증 단계 (체크섬·release.json 형식·적재 순서)
│       └── test_model_switch_db.py      ← 운영 이력 합성·버전 전환 통합 테스트 (실제 PostgreSQL)
│
├── db/
│   ├── README.md                        ← 테이블 실행 순서·모델 버전 관리·시간 규약
│   ├── sql/                             ← DB 컨테이너 첫 기동 시 자동 실행되는 스키마 (001~010 순서)
│   │   ├── core.sql                     ← tools·users·faults·maintenance_records (+ 설비·고장 이력 시드)
│   │   ├── models.sql                   ← models: 모델 버전 레지스트리
│   │   ├── predictions.sql              ← phm_ts() 함수 + predictions (버전별 10분 예측)
│   │   ├── alarms.sql                   ← alarms (버전별 발령 경보)
│   │   ├── alarm_causes.sql             ← alarm_causes (경보별 피처 기여도·권장 조치)
│   │   ├── alarm_state.sql              ← alarm_state (경보 상태머신 스냅샷)
│   │   ├── feature_subsystem_mapping.sql ← 피처 → 설비 부위·권장 조치 매핑
│   │   ├── logs.sql                     ← logs (원천 센서 로그, 테이블만)
│   │   ├── model_deployments.sql        ← 설비별 활성 버전 구간 (운영 이력)
│   │   └── model_events.sql             ← 등록·판정·전환·롤백 감사 이력
│   └── ci/make_seed.py                  ← CI용 더미 모델 릴리스(ci_dummy_v1.0) 생성
│
├── ml/
│   ├── README.md                        ← ML 설치·실행 순서·모델 요약
│   ├── requirements-train.txt           ← GitHub Actions 러너 재학습용 고정 의존성
│   ├── data/                            ← 원천 데이터 interim/ (git 제외, Release mlops-data-v1)
│   ├── scripts/                         ← 실행 스크립트 + 공용 라이브러리 (API·MLOps도 import)
│   │   ├── 01_train.py                  ← 18모델 학습·임계값 보정, 전처리기·폴드 캐시 저장
│   │   ├── 02_evaluate.py               ← 시험 구간(70~100%) 성능·95% CI
│   │   ├── 03_predict.py                ← 배치 추론·경보 발령·TreeSHAP 원인 진단
│   │   ├── 04_export_for_db.py          ← DB 적재용 CSV 4종 생성
│   │   ├── run_cycles.py                ← 재생 재학습 사이클 (재학습 → 그림자 평가 → 게이트 → 릴리스)
│   │   ├── retrain_next.py              ← 주기 자동 재학습: 다음 사이클 1회 (러너에서 실행)
│   │   ├── package_release.py           ← 모델 묶음 + DB CSV → 릴리스 폴더
│   │   ├── publish_release.py           ← 릴리스 로컬 적재 / GitHub Release 업로드 + EC2 적재
│   │   ├── config.py                    ← 경로·환경변수, 18피처 순서, 설비 부위 매핑, 임계값 상수
│   │   ├── data.py                      ← 4초 원천 로드, 고장 병합, 10분 격자, 72h purge 분할
│   │   ├── features.py                  ← 18피처 산출, 폴드별 정규화·PM 기준선
│   │   ├── model.py                     ← 3종 GBDT 학습·저장·로드, 앙상블 추론
│   │   ├── alarm.py                     ← P1/P2 경보 상태머신 + 고압 R2/R4 규칙
│   │   ├── explain.py                   ← TreeSHAP → 6개 설비 부위·alarm_causes 변환
│   │   ├── evaluate.py                  ← 사건 단위 채점, 재현율·F2·FA/wk, 95% CI
│   │   ├── streaming.py                 ← 10분 단위 증분 추론 워커
│   │   ├── 05_monitor_drift.py          ← [데모] 센서 PSI·주간 오경보·입력 품질 감시
│   │   ├── 06_retrain_and_gate.py       ← [데모] 확장 재학습 → 섀도 평가 → 승격 게이트·롤백 훈련
│   │   ├── 07_shadow_eval.py            ← [데모] 동결 후보 모델 무발송 섀도 평가
│   │   ├── run_rolling_demo.py          ← [데모] 70~80% 운영 → 80~100% 평가 전체 시뮬레이션
│   │   ├── rollback.py                  ← [데모] 직전 버전 롤백 + SHA-256 확인
│   │   └── verify_run.py                ← [데모] 저장된 산출물·해시체인 재검증
│   ├── mlops/                           ← 경량 MLOps 라이브러리
│   │   ├── README.md                    ← 재학습·승격 게이트·자동 재학습 상세
│   │   ├── cycles.py                    ← 재생 사이클 오케스트레이터 (경계·버전·판정 → 릴리스)
│   │   ├── pipeline.py                  ← 원천 → 폴드별 피처 → 후보 학습·미래 평가 (시간 필터로 누수 차단)
│   │   ├── gate.py                      ← 승격 게이트 판정, 실패 지표로 거절 사유 작성
│   │   ├── monitor.py                   ← 센서 PSI·주간 오경보·입력 품질 감시 (재학습 권고만)
│   │   ├── recalibrate.py               ← 재학습 없이 경보 임계값만 재보정
│   │   ├── evaluation.py                ← 운영 경보 상태머신 기반 사건 평가
│   │   ├── validate_input.py            ← 입력 품질 관문 (필수 열·시각 순서·유효 비율)
│   │   ├── release.py                   ← 릴리스 폴더(번들·CSV·release.json·SHA256SUMS) 생성·검증
│   │   ├── publish.py                   ← GitHub Release 업로드 → load-model 워크플로 실행
│   │   ├── logging_config.py            ← 공용 logging 설정 (stderr 분리, --log-level)
│   │   ├── runtime/                     ← 폴드별 전처리·예측·경보 상태머신 런타임
│   │   ├── registry.py                  ← [데모] 로컬 파일 레지스트리 (해시체인 감사)
│   │   ├── storage.py                   ← [데모] 모델 파일·관리 정보 저장 어댑터
│   │   ├── demo.py · cli.py             ← [데모] 롤링 시뮬레이션과 명령 어댑터
│   │   ├── policy.py                    ← [데모] 운영 정책 기본값
│   │   └── verify.py                    ← [데모] 저장 산출물 독립 검증
│   ├── tests/                           ← 오프라인 pytest
│   │   ├── test_ml_core_unit.py         ← 설정 상수·경보 상태머신·사건 채점·게이트·입력 품질
│   │   ├── test_mlops_cycles.py         ← 사이클 경계·버전·판정 → 릴리스 규칙
│   │   ├── test_mlops_smoke.py          ← 레지스트리·드리프트·재보정·누수 방지·결정성 스모크
│   │   ├── test_retrain_next.py         ← 주기 재학습 상태 저장·복원·업로드 보호
│   │   └── test_logging_config.py       ← 로그 레벨 우선순위·stderr 분리
│   └── docs/
│       ├── model_review_report.md       ← 최종 모델 검토 보고서 (성능·신뢰구간·한계)
│       ├── model_architecture.md        ← 모델 아키텍처 다이어그램
│       └── db_handoff_model.md          ← DB 연동 스키마·산출물 명세
│
├── outputs/                             ← 실행 산출물 (git 제외, README만 추적)
│   ├── README.md                        ← 산출물 폴더·컬럼 설명
│   ├── models/                          ← 18개 모델 + 전처리기 + manifest (릴리스 bundle)
│   ├── fold_cache/                      ← 폴드별 10분 18피처 캐시
│   ├── db_export/                       ← DB 적재용 CSV 4종
│   ├── eval.json                        ← 시험 구간 평가 요약 (95% CI)
│   ├── releases/<버전>/                 ← 적재기가 읽는 릴리스 폴더 (API 컨테이너 /app/releases)
│   └── release_dist/                    ← GitHub Release 첨부용 tar.gz
│
├── ops/ec2/trigger-retrain.sh           ← EC2 cron이 매월 1일 00:00 KST 재학습 워크플로 실행 요청
├── docs/
│   ├── SETUP.md                         ← 개발 환경 세팅 매뉴얼
│   ├── CICD.md                          ← GitHub Actions 배포·모델 적재·EC2 설정
│   └── MLOPS_RELEASE.md                 ← 릴리스 폴더 형식·운영 이력 합성·버전 전환 규칙
├── .github/
│   ├── workflows/
│   │   ├── ci.yml                       ← PR 검사: 이미지 빌드·compose 검증·pytest·릴리스 적재·DB 통합 테스트
│   │   ├── deploy.yml                   ← main 머지 시 EC2 배포 (실패 시 자동 롤백)
│   │   ├── load-model.yml               ← 모델 릴리스 EC2 적재 (시험 적재 → 실제 적재)
│   │   └── retrain.yml                  ← 주기 자동 재학습 (러너 학습 → 릴리스 → load-model 호출)
│   ├── dependabot.yml                   ← GitHub Actions 버전 업데이트 PR (월 1회)
│   └── pull_request_template.md         ← PR 템플릿
├── docker-compose.yml                   ← 로컬 실행 (db + api, 코드 자동 반영, DB는 메모리 tmpfs)
├── docker-compose.prod.yml              ← 배포용 덮어쓰기 (이미지 코드로 실행, DB는 named volume)
├── .env.example                         ← DB 계정·포트·MLOps 제어 토큰 환경변수 예시
├── environment.yml                      ← Conda 환경 정의 (Python 3.12 + requirements.txt)
└── requirements.txt                     ← 로컬 전체 의존성 (api/requirements.txt 포함 + 분석용)
```

- `[데모]` = 팀원 1사이클 데모(로컬 레지스트리) 파일로 배포·DB·대시보드 경로에서는 미사용 — [MLOps 안내](ml/mlops/README.md) 참고

</details>


## 📄관련 문서

| 내용 | 문서 |
|---|---|
| 처음 세팅 (clone → Docker → API 테스트) | [docs/SETUP.md](docs/SETUP.md) |
| 모델 학습·평가·추론 실행, 공용 모듈 | [ml/README.md](ml/README.md) |
| 모델 성능·신뢰구간·한계 | [ml/docs/model_review_report.md](ml/docs/model_review_report.md) |
| 모델 구조 다이어그램 | [ml/docs/model_architecture.md](ml/docs/model_architecture.md) |
| 재학습·승격 게이트·자동 재학습 | [ml/mlops/README.md](ml/mlops/README.md) |
| 릴리스 폴더 형식·버전 전환 규칙 | [docs/MLOPS_RELEASE.md](docs/MLOPS_RELEASE.md) |
| DB 테이블·실행 순서·ERD | [db/README.md](db/README.md), [ERD 이미지](#db-구조) |
| 산출물 폴더·컬럼 설명 | [outputs/README.md](outputs/README.md) |
| GitHub Actions 배포·모델 적재·EC2 설정 | [docs/CICD.md](docs/CICD.md) |


## 📦관련 저장소

- [wafers-dashboard](https://github.com/posco-knda-da3-wafers/wafers-dashboard) — 현장 운영 대시보드 (위험도·알람·조치 기록·모델 전환)
- [팀 프로필](https://github.com/posco-knda-da3-wafers) — 프로젝트 소개