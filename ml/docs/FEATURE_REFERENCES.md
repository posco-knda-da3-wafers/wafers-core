# 피처 엔지니어링 근거 (03_build_features.py)

선행연구·GitHub 저장소에서 가져온 방법과, 실제 데이터 검증·과적합 진단을 거쳐 개편한 사항을 정리한다.
설정값은 모두 sscripts/common.pys의 "피처 엔지니어링 (03번)" 부분에 있다.

## 1. 참고한 자료

| 약칭 | 자료 | 가져온 것 |
|---|---|---|
| Singh 2018 | Singh et al., *Concurrent Estimation of Remaining Useful Life for Multiple Faults in an Ion Etch Mill*, PHM 2018. https://doi.org/10.36001/phmconf.2018.v10i1.591 | 식각 100행 단기 시간영역 통계 |
| Huang 2018 | Huang et al., *Remaining Useful Life Estimation for Systems with Abrupt Failures*, PHM 2018. https://doi.org/10.36001/phmconf.2018.v10i1.590 | 냉각 압력-유량 잔차, 셔터 위치 비율, 일정 간격 확인 시점 |
| Vishnu 2018 | Vishnu TV et al., *Recurrent Neural Networks for Online RUL Estimation in Ion Mill Etching System*, PHM 2018. https://doi.org/10.36001/phmconf.2018.v10i1.589 | 식각 중(셔터 = 1) 기준 분석, 극심한 불균형 보정 |
| Minami & Lee 2025 | Minami & Lee, *Similarity-based Framework for RUL Prediction in Semiconductor Manufacturing Equipment*, PHM Asia-Pacific 2025 | 운전조건별 정규화(학습 구간 통계만 사용), 추세·드리프트 피처 |
| 우리 EDA 및 과적합 진단 | soutputs/all_tools/window_decision.mds, soutputs/all_tools/model_by_fault_type/comparison.mds | 극단 스파이크로 인한 sstds 7~500배 팽창, 톱니형 카운터 리셋(추정 PM), 무가동 연타 고장 병합, 고장 유발 공백 누수 차단 |

## 2. 피처 묶음 (총 169개)

| 묶음 | 피처 이름 예 | 핵심 설계 및 기존 대비 개선 |
|---|---|---|
| A. 강건 운전조건 정규화 | (물리 센서 12개 + 잔차 1개 입력) | smean/stds → **smedian / IQR(MAD 보완)s**로 교체하고 **s(recipe, recipe_step)s → srecipes → stools** 3단계 계층 적용. 극단 스파이크(s9~16s)로 sstds가 수십~수백 배 팽창하던 문제 해결 |
| B. 강건 냉각 잔차 | sFLOWCOOL_RESIDUAL__mean_6hs | 전체 레시피 OLS 2차식 → 상하위 1% 극단치 제거 후 **레시피별 강건 선형 회귀 s압력 = f(유량, 빔전류)s** 잔차로 변경 |
| C. 세션 제한 단기 통계 | sFLOWCOOLPRESSURE__w100_mins | 30분 이상 끊김을 넘지 않도록 **가동 세션 내부로 sw100s 제한**. 과적합 유발 고차모멘트(sskew/kurt/crest/shapes 68개) 제거, 핵심 채널에 부호 보존 smin/maxs 추가 |
| D. 다중 스케일·극값·장기 드리프트 | s__drift_6h_vs_7ds, s__frac_below_n3_24hs | 기존 1h/6h에 **24h/7d(168h) 드리프트** 추가. 냉각·진공 핵심 4채널에 6h/24h smin/maxs 및 s±3σs 이탈 비율(간헐적 압력 micro-drop 포착) 추가 |
| E. 추정 PM(카운터 리셋)·가동 부하 | shours_since_source_resets, setch_hours_last_24hs, s__drift_vs_post_resets | 시점 좌표 암기를 유발하던 누적 카운터 52개(s__lasts 및 z통계) 제거 → **톱니 리셋(급감 ≤ -0.5) 이후 경과/식각시간**, 최근 24h/7d 실제 식각시간, 리셋 직후 24h 기준선 대비 현재 드리프트로 대체 |
| F. 공정 맥락·재가동 오버슈트 | sshutter_1_share_1hs, srestart_pressure_overshoot_1hs | 셔터 5개 값 최근 1h 비율 + 비식각/전환 구간(sshutter != 1s) 최근 1h 최대 압력 z값(재가동 고압 이상 포착) |
| G. 멈춤·재가동 (누수 차단) | sin_gap_nows, shours_since_restarts, sgaps_last_24hs | **고장 유발 공백(s[gap_start - 1h, gap_end]s 내 고장 포함)을 제외**해 간접 고장 이력 누수 차단. swindow_age_minutess는 순수 센서 묶음(ssensor_signals)에서 분리 |
| H. 고장 이력 (분리 트랙) | shours_since_fault_anys, sfaults_last_24hs, sfaults_last_7ds | 재발 감시 트랙(shistory_onlys / salls)에만 사용. 순수 센서 예지 모델(score_sensors, ssensor_signals)과 명시적으로 분리 |

## 3. 사건·에피소드·라벨 정의

- **무가동 연타 병합 (scommon.merge_fault_recordss)**: 같은 유형 고장이 1시간 이내이거나, 사이에 실제 식각 가동(sshutter == 1s)이 **20분(300행) 미만**이면 1건으로 병합(정지·정비 중 센서 0행 연타 제거).
- **독립 초발 에피소드 (scommon.mark_fault_episodess)**: 직전 동일 유형 고장 이후 달력 **24시간 이상 AND 실제 식각 가동 6시간 이상** 경과한 사건을 초발(sis_onset=Trues)로 구분하고, 에피소드 진행 중 시점(sin_active_episode_*s)을 별도 표시.
- **통합 타겟 (scooling_losss)**: spressure_lows와 sleaks을 묶은 냉각 압력손실·누설 계통 타겟 추가.

## 4. 누수·과적합 방지 규칙

| 규칙 | 적용 위치 |
|---|---|
| 모든 피처는 확인 시점 이전 과거 창만 사용 (리셋 후 기준선도 리셋 후 24h 경과 시점부터만 적용) | sscripts/03_build_features.pys |
| 정상 기준(smedian/IQRs, 냉각 잔차)은 장비별 시간순 앞 70% 정상 식각 행만 사용 | sscripts/03_build_features.pys |
| 학습/검증/평가 분할 경계 퍼지(purge) **24h → 72h** 확대 | sscripts/common.pys, sscripts/modeling.pys |
| 학습 시 **가동 중(sfreshs) 시점 + 1시간 스트라이드 + 에피소드 균등 가중치(단일 장비 상한 20%)** 적용 | sscripts/modeling.pys |
| sLightGBMs/sXGBoosts/sHistGBs/sMLPs/sGRUs 용량 축소·강한 L1/L2·sHistGBs 랜덤 검증 누수 제거 | sscripts/modeling.pys, sscripts/08_compare_models.pys |
