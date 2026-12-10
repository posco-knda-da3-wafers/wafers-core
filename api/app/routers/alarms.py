from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import AlarmDetail

router = APIRouter(prefix="/api/alarms", tags=["alarms"])

ALARM_SQL = text("""
SELECT id AS alarm_id, tool_id, model_version, alarm_tier, alarm_prob, threshold_used, fired_ts,
       history_abs_share_pct, sensor_abs_share_pct, alarm_domain, is_escalation,
       parent_id AS parent_alarm_id, active_until_ts AS active_until,
       shap_model_track, base_logit
FROM alarms
WHERE id = :alarm_id
""")

# 부위별 집계: (subsystem, feature_group) 단위로 위험(risk) 비중과 전체 비중을 합산.
# top_action 은 risk 요인 중 비중 1위의 권장 조치 (risk 가 없으면 배열이 NULL 이라 결과도 NULL).
# 위험 비중이 큰 부위부터 정렬 → 절개도 강조 순위.
SUBSYSTEMS_SQL = text("""
SELECT subsystem,
       feature_group AS "group",
       coalesce(sum(abs_share_pct) FILTER (WHERE direction = 'risk'), 0) AS risk_share_pct,
       (array_agg(recommended_action ORDER BY abs_share_pct DESC)
            FILTER (WHERE direction = 'risk'))[1] AS top_action,
       sum(abs_share_pct) AS abs_share_pct
FROM alarm_causes
WHERE alarm_id = :alarm_id
GROUP BY subsystem, feature_group
ORDER BY risk_share_pct DESC, abs_share_pct DESC
""")

CAUSES_SQL = text("""
SELECT feature_kr, feature_value, direction, abs_share_pct, rank_in_group,
       feature_group, feature_name, subsystem, shap_logit, group_abs_share_pct,
       recommended_action
FROM alarm_causes
WHERE alarm_id = :alarm_id
ORDER BY abs_share_pct DESC
""")


@router.get("/{alarm_id}", response_model=AlarmDetail)
def alarm_detail(alarm_id: int, db: Session = Depends(get_db)):
    params = {"alarm_id": alarm_id}
    alarm = db.execute(ALARM_SQL, params).mappings().first()
    if alarm is None:
        raise HTTPException(status_code=404, detail=f"경보 {alarm_id} 가 없습니다")

    return {
        "alarm": alarm,
        "subsystems": db.execute(SUBSYSTEMS_SQL, params).mappings().all(),
        "causes": db.execute(CAUSES_SQL, params).mappings().all(),
    }
