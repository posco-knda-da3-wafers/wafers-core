from __future__ import annotations
import os
from pathlib import Path
SCRIPTS_DIR = Path(__file__).resolve().parent
ML_ROOT = SCRIPTS_DIR.parent
REPO_ROOT = ML_ROOT.parent
DATA_DIR = Path(os.environ.get('MLOPS_DATA_DIR', 'data'))
RAW_DIR = Path(os.environ.get('PHM_RAW_DIR', DATA_DIR / 'raw/phm_data_challenge_2018'))
INTERIM_DIR = DATA_DIR / 'interim'
PROCESSED_DIR = DATA_DIR / 'processed'
FAULTS_PATH = INTERIM_DIR / 'faults.parquet'
INTERIM_MANIFEST_PATH = INTERIM_DIR / 'manifest.json'
OUTPUTS_DIR = Path(os.environ.get('MLOPS_STATE_DIR', 'demo_runs'))
FINAL_MODELS_DIR = Path(os.environ.get("WAFERS_MODELS_DIR", OUTPUTS_DIR / "models"))
PREPROCESSORS_DIR = Path(os.environ.get('WAFERS_PREPROCESSORS_DIR', FINAL_MODELS_DIR / 'preprocessors'))
FOLD_CACHE_DIR = OUTPUTS_DIR / 'fold_cache'
TIME_COLUMN = 'time'
TOOL_COLUMN = 'Tool'
SHUTTER_COLUMN = 'FIXTURESHUTTERPOSITION'
CORE_SENSOR_CHANNELS: tuple[str, ...] = ('ETCHPBNGASREADBACK', 'ACTUALROTATIONANGLE', 'FLOWCOOLPRESSURE', 'FLOWCOOLFLOWRATE', 'IONGAUGEPRESSURE')
CORE_USAGE_COUNTER_COLUMNS: tuple[str, ...] = ('ETCHSOURCEUSAGE', 'ETCHAUXSOURCETIMER', 'ETCHAUX2SOURCETIMER')
CORE_REQUIRED_RAW_COLUMNS: tuple[str, ...] = (TIME_COLUMN, TOOL_COLUMN, SHUTTER_COLUMN, 'recipe', 'recipe_step') + CORE_SENSOR_CHANNELS + CORE_USAGE_COUNTER_COLUMNS
FAULT_TYPES: tuple[str, ...] = ('pressure_low', 'pressure_high', 'leak')
COOLING_LOSS_TYPES: tuple[str, ...] = ('pressure_low', 'leak')
FAULT_TYPE_BY_TTF_COLUMN: dict[str, str] = {'TTF_FlowCool Pressure Dropped Below Limit': 'pressure_low', 'TTF_Flowcool Pressure Too High Check Flowcool Pump': 'pressure_high', 'TTF_Flowcool leak': 'leak'}
CORE_HISTORY_FEATURES: tuple[str, ...] = ('hours_since_fault_any', 'hours_since_fault_pressure_low', 'hours_since_fault_pressure_high', 'hours_since_fault_leak', 'faults_last_24h', 'faults_last_7d', 'hours_since_fault_cooling_loss', 'log1p_hours_since_cooling_loss')
CORE_SENSOR_FEATURES: tuple[str, ...] = ('ETCHPBNGASREADBACK__std_6h', 'ACTUALROTATIONANGLE__std_6h', 'etch_hours_since_source_reset', 'ETCHPBNGASREADBACK__w100_std', 'FLOWCOOLPRESSURE__drift_vs_post_reset', 'FLOWCOOLFLOWRATE__std_6h', 'hours_since_aux2_reset', 'hours_since_source_reset', 'IONGAUGEPRESSURE__frac_below_n3_24h', 'hours_since_aux_reset')
CORE_FEATURES: tuple[str, ...] = CORE_HISTORY_FEATURES + CORE_SENSOR_FEATURES
HOURS_COOL = 'hours_to_cooling_loss'
ONSET_COOL = 'hours_to_onset_cooling_loss'
HOURS_LOW = 'hours_to_pressure_low'
HOURS_LEAK = 'hours_to_leak'
HOURS_HIGH = 'hours_to_pressure_high'
HOURS_TO_COLS: tuple[str, ...] = ('hours_to_fault', 'hours_to_onset_fault', 'hours_to_cooling_loss', 'hours_to_onset_cooling_loss', 'hours_to_pressure_low', 'hours_to_onset_pressure_low', 'hours_to_leak', 'hours_to_onset_leak', 'hours_to_pressure_high', 'hours_to_onset_pressure_high')
HISTORY_SUBSYSTEM = '최근 고장 재발이력'
SUBSYSTEM_ACTIONS: dict[str, str] = {HISTORY_SUBSYSTEM: '직전 고장 근본조치 완료 여부 및 최근 재발 이력 재확인', '연속 고부하·소모품/PM 경과': '소스·보조전원 PM 주기, 누적 식각 부하 및 소모품 교체 상태 점검', '진공·가스 계통 변동이상': 'PBN 가스 리드백 안정성 및 챔버 이온게이지 진공 하한 이탈 점검', '냉각압력 PM기준 드리프트': 'PM(소스리셋) 기준 대비 냉각압력 하강 및 레귤레이터·압력라인 점검', '냉각유량 변동·제어이상': '냉각수 유량 제어기(MFC)·공급 펌프 유량 변동성 점검', '회전 기구부 변동이상': '웨이퍼 회전각 구동부 변동 및 공정 전환 상태 점검'}
FEATURE_MAP_18: dict[str, tuple[str, str, str, str]] = {'hours_since_fault_any': ('history', HISTORY_SUBSYSTEM, '직전 전체고장 경과시간', '가장 최근 임의 유형 고장 후 경과(h)'), 'hours_since_fault_pressure_low': ('history', HISTORY_SUBSYSTEM, '직전 저압고장 경과시간', '가장 최근 냉각 저압 고장 후 경과(h)'), 'hours_since_fault_pressure_high': ('history', HISTORY_SUBSYSTEM, '직전 고압고장 경과시간', '가장 최근 냉각 고압 고장 후 경과(h)'), 'hours_since_fault_leak': ('history', HISTORY_SUBSYSTEM, '직전 누출고장 경과시간', '가장 최근 냉각 누출 고장 후 경과(h)'), 'faults_last_24h': ('history', HISTORY_SUBSYSTEM, '최근 24h 고장 횟수', '과거 24시간 내 누적 고장 발생 건수'), 'faults_last_7d': ('history', HISTORY_SUBSYSTEM, '최근 7일 고장 횟수', '과거 7일간 누적 고장 발생 건수'), 'hours_since_fault_cooling_loss': ('history', HISTORY_SUBSYSTEM, '직전 냉각손실 경과시간', '저압·누출 통합 직전 냉각고장 후 경과(h)'), 'log1p_hours_since_cooling_loss': ('history', HISTORY_SUBSYSTEM, '직전 냉각손실 경과(로그)', 'log1p(직전 냉각손실 경과시간)'), 'ETCHPBNGASREADBACK__std_6h': ('sensor', '진공·가스 계통 변동이상', 'PBN 가스 리드백 6h 변동성', '최근 6h PBN 가스 유량/압력 리드백 표준편차'), 'ACTUALROTATIONANGLE__std_6h': ('sensor', '회전 기구부 변동이상', '웨이퍼 회전각 6h 변동성', '최근 6h 실제 회전각 표준편차(기구부/전환 흔들림)'), 'etch_hours_since_source_reset': ('sensor', '연속 고부하·소모품/PM 경과', '소스 리셋 후 누적 식각시간', '추정 PM(소스 카운터 리셋) 이후 실 식각 누적시간(h)'), 'ETCHPBNGASREADBACK__w100_std': ('sensor', '진공·가스 계통 변동이상', 'PBN 가스 리드백 단기(w100) 변동성', '최근 식각 100샘플(~6.7분) PBN 가스 변동성'), 'FLOWCOOLPRESSURE__drift_vs_post_reset': ('sensor', '냉각압력 PM기준 드리프트', '냉각압력 PM기준 대비 드리프트', '소스 리셋 직후 24h 정상 기준 대비 현재 6h 냉각압력 편차'), 'FLOWCOOLFLOWRATE__std_6h': ('sensor', '냉각유량 변동·제어이상', '냉각유량 6h 변동성', '최근 6h FlowCool 유량 표준편차'), 'hours_since_aux2_reset': ('sensor', '연속 고부하·소모품/PM 경과', '보조전원2 리셋 후 경과시간', '보조전원2(Aux2) 카운터 리셋 이후 경과시간(h)'), 'hours_since_source_reset': ('sensor', '연속 고부하·소모품/PM 경과', '소스 리셋 후 경과시간', '추정 소스 PM 이후 달력 경과시간(h)'), 'IONGAUGEPRESSURE__frac_below_n3_24h': ('sensor', '진공·가스 계통 변동이상', '이온게이지 진공 -3σ 하회비율(24h)', '최근 24h 챔버 진공도가 정상 -3σ 아래로 이탈한 비율'), 'hours_since_aux_reset': ('sensor', '연속 고부하·소모품/PM 경과', '보조전원1 리셋 후 경과시간', '보조전원(Aux) 카운터 리셋 이후 경과시간(h)')}
SECONDS_PER_HOUR = 3600
CHECKPOINT_MINUTES = 10
FRESH_WINDOW_MAX_MINUTES = 30.0
FAULT_MERGE_HOURS = 1.0
FAULT_MIN_ETCHING_MINUTES = 20.0
EPISODE_MIN_WALL_HOURS = 24.0
EPISODE_MIN_ETCHING_HOURS = 6.0
OBSERVABLE_MIN_ETCHING_ROWS = 30
POST_FAULT_EXCLUDE_HOURS = 1.0
GAP_EVENT_MINUTES = 30.0
GAP_LOOKBACK_HOURS = 24.0
FEATURE_HISTORY_DAYS = 7
MIN_REGIME_ROWS = 500
WINDOW_ROWS = 100
MIN_ROWS_IN_WINDOW = 10
COUNTER_RESET_DROP_THRESHOLD = 0.5
ROBUST_Z_CLIP = 15.0
IQR_TO_STD = 1.3489795
MAD_TO_STD = 1.4826
MIN_SCALE_EPS = 1e-06
LF_FOLDS: tuple[tuple[str, float, float | None], ...] = (('fold1', 0.4, 0.475), ('fold2', 0.475, 0.55), ('fold3', 0.55, None))
FOLD_WEIGHTS: tuple[float, ...] = (0.25, 0.35, 0.4)
FAMILIES: tuple[str, ...] = ('lgb', 'xgb', 'cat')
CAL_START_FRAC = 0.55
CAL_END_FRAC = 0.7
TEST_START_FRAC = 0.7
SPLIT_PURGE_HOURS = 72.0
P1_WINDOW_HOURS = 3
P2_WINDOW_HOURS = 12
HORIZONS: tuple[int, int] = (P1_WINDOW_HOURS, P2_WINDOW_HOURS)
LABEL_WINDOW_HOURS = 12.0
NORMAL_MIN_HOURS = 48.0
BUFFER_MAX_HOURS = 72.0
NO_FUTURE_FAULT_HOURS = 1000000000.0
TRAIN_STRIDE_STEPS = 6
RANDOM_SEED = 42
EXCLUDED_TOOL = '03M02'
DEFAULT_THR_P1 = 0.081336
DEFAULT_THR_P2 = 0.127950
DEFAULT_CAL_FA_P1 = 1.0667
DEFAULT_CAL_FA_P2 = 2.0
OPERATING_POINT_PRESETS: dict[str, dict[str, float]] = {
    'FA_0.5': {'p1_fa_target': 0.2667, 'p2_fa_target': 0.5, 'thr_p1': 0.187072, 'thr_p2': 0.369806},
    'FA_1.0': {'p1_fa_target': 0.5333, 'p2_fa_target': 1.0, 'thr_p1': 0.12876, 'thr_p2': 0.268384},
    'FA_1.5': {'p1_fa_target': 0.8, 'p2_fa_target': 1.5, 'thr_p1': 0.099131, 'thr_p2': 0.177334},
    'FA_2.0': {'p1_fa_target': 1.0667, 'p2_fa_target': 2.0, 'thr_p1': 0.081336, 'thr_p2': 0.12795},
    'FA_2.5': {'p1_fa_target': 1.3333, 'p2_fa_target': 2.5, 'thr_p1': 0.05817, 'thr_p2': 0.09107},
    'FA_3.0': {'p1_fa_target': 1.6, 'p2_fa_target': 3.0, 'thr_p1': 0.044841, 'thr_p2': 0.05912},
    'FA_4.0': {'p1_fa_target': 2.1333, 'p2_fa_target': 4.0, 'thr_p1': 0.030246, 'thr_p2': 0.031813},
}
ALARM_DEBOUNCE_STEPS = 2
ALARM_COOLDOWN_HOURS = 12.0
DEBOUNCE_MAX_STEP_GAP_SEC = CHECKPOINT_MINUTES * 60.0 * 1.5
MIN_LEAD_HOURS = 1.0
BOUNDARY_LOGIT_BAND = 0.25
STAGE2_STATUS = 'disabled'
PRESSURE_HIGH_OPERATIONAL_RULES: tuple[str, ...] = ('R2', 'R4')
R2_MIN_GAP_HOURS = 12.0
R2_MAX_RESTART_HOURS = 2.0
R4_MAX_PREV_HIGH_HOURS = 24.0
