"""운영 이력 합성: 여러 모델 버전의 예측·경보 중 "그 시각에 활성이던 버전"의 행만 고르는 SQL 조각.

model_deployments 는 설비별로 [from_sec, to_sec) 동안 활성이던 버전을 기록한다(겹침은 DB 제약이 막음).
예측·경보를 이 표와 조인하면 각 시각에 한 버전의 값만 남아, 중간에 버전을 바꿔도 그래프가 끊기지 않고
교대 시각부터 새 버전 값으로 이어진다.

- 예측 p: p.checkpoint_sec 가 같은 버전 교대 구간 안에 있을 때만 보인다.
- 경보 a: 발령 시각이 그 버전 구간 안일 때만 보이고, 유지 종료는 교대 시각에서 잘린다
  (구버전 경보가 새 버전 구간까지 활성으로 남지 않게). LEAST 는 NULL(끝이 열린 구간)을 무시한다.
"""

# 예측 테이블 별칭 p 를 활성 버전 행으로 제한하는 JOIN
DEPLOYED_PREDICTIONS_JOIN = """
JOIN model_deployments d
  ON d.tool_id = p.tool_id AND d.model_version = p.model_version
 AND p.checkpoint_sec >= d.from_sec AND (d.to_sec IS NULL OR p.checkpoint_sec < d.to_sec)
"""

# 화면에 보이는 경보 (WITH 절에 넣어 쓴다). until_sec = 교대 시각에서 자른 유지 종료 시각
SHOWN_ALARMS_CTE = """
shown_alarms AS (
    SELECT a.id, a.model_version, a.tool_id, a.fired_sec, a.fired_ts, a.alarm_tier, a.alarm_domain,
           a.alarm_prob, LEAST(a.active_until_sec, d.to_sec) AS until_sec
    FROM alarms a
    JOIN model_deployments d
      ON d.tool_id = a.tool_id AND d.model_version = a.model_version
     AND a.fired_sec >= d.from_sec AND (d.to_sec IS NULL OR a.fired_sec < d.to_sec)
)
"""

# 설비별로 시각 :as_of 에 활성인 버전 (WITH 절용)
CURRENT_VERSIONS_CTE = """
current_versions AS (
    SELECT tool_id, model_version, from_sec, source
    FROM model_deployments
    WHERE from_sec <= :as_of AND (to_sec IS NULL OR to_sec > :as_of)
)
"""
