#!/usr/bin/env bash
# EC2 cron 에서 GitHub Actions "Retrain (scheduled)" 를 실행 요청한다 (workflow_dispatch, ref=develop).
# 학습은 GitHub 러너가 하고, EC2 는 정해진 시각에 API 만 호출한다 (GitHub schedule 은 시각 보장이 없어서).
#
# 준비: Fine-grained token (저장소 wafers-core 만, 권한 Actions: Read and write) 을
#       ~/.config/wafers/retrain-token 에 저장, chmod 600.
# 사용: ~/bin/trigger-retrain.sh                 # 바로 요청
#       ~/bin/trigger-retrain.sh --kst-first-only  # 한국 날짜가 1일일 때만 요청 (월 1회 운영용)
# 기록: ~/wafers-retrain-trigger.log (시각·HTTP 코드. 토큰은 남기지 않음. 토큰 만료 시 HTTP 401)
#
# crontab (EC2 는 UTC. 매월 1일 00:00 KST = 전달 말일 15:00 UTC → 28~31일에 깨어나 한국 날짜 1일만 요청):
#   0 15 28-31 * * /home/ubuntu/bin/trigger-retrain.sh --kst-first-only # wafers-retrain
# 시연(지정 시각 1회, 분 시 일 월): 33 7 10 12 * /home/ubuntu/bin/trigger-retrain.sh # wafers-test
set -uo pipefail

REPO="posco-knda-da3-wafers/wafers-core"
WORKFLOW="retrain.yml"
REF="develop"
TOKEN_FILE="${HOME}/.config/wafers/retrain-token"
LOG="${HOME}/wafers-retrain-trigger.log"

log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

if [ "${1:-}" = "--kst-first-only" ] && [ "$(TZ=Asia/Seoul date +%d)" != "01" ]; then
  exit 0
fi

if [ ! -s "$TOKEN_FILE" ]; then
  log "실패: 토큰 파일 없음 ($TOKEN_FILE)"
  exit 1
fi

body=$(mktemp)
code=$(curl -sS -o "$body" -w '%{http_code}' -X POST \
  -H "Authorization: Bearer $(cat "$TOKEN_FILE")" \
  -H "Accept: application/vnd.github+json" \
  -H "X-GitHub-Api-Version: 2022-11-28" \
  "https://api.github.com/repos/${REPO}/actions/workflows/${WORKFLOW}/dispatches" \
  -d "{\"ref\":\"${REF}\"}")

if [ "$code" = "204" ]; then
  log "요청 성공: ${WORKFLOW}@${REF} (HTTP 204)"
  rm -f "$body"
  exit 0
fi
log "요청 실패: HTTP ${code} $(head -c 300 "$body" | tr '\n' ' ')"
rm -f "$body"
exit 1
