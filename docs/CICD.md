# CI/CD (GitHub Actions → EC2)

## 흐름
```
feat/* → develop PR   → CI(ci.yml): API 이미지 빌드 + compose 문법 검증
develop → main PR     → CI
main 머지(push)       → 배포(deploy.yml): EC2 SSH → 코드 갱신 → compose up -d --build → /health/db 확인
                                         → DB 가 비어 있으면 outputs/releases 의 모든 모델 릴리스 적재
                                         └ 실패 시 이전 커밋으로 자동 롤백, 워크플로는 실패로 표시
모델 릴리스(로컬)     → publish_release.py: GitHub Release(model-<버전>) 업로드 → 모델 적재(load-model.yml) 실행
                                         → EC2 로 전송 → 시험 적재(dry-run) → 실제 적재 → /health/db 확인
주기 재학습(retrain.yml)→ 매월 1일 00:00 KST EC2 cron 이 실행 요청: 러너가 다음 사이클 재학습·판정 → model-<버전> 업로드
                                         → load-model.yml 호출 → EC2 적재 (사람 실행 없음)
```

- PR 머지는 사람이 직접 합니다. 자동인 것은 main 에 반영된 뒤의 배포입니다.
- main push 중 `api/`, `db/`, `docker-compose*.yml`, `deploy.yml` 이 바뀐 경우에만 배포합니다. 문서만 바뀐 경우는 배포하지 않습니다.
- 평소 배포는 DB 를 건드리지 않습니다. `pgdata` 볼륨이 유지됩니다.

## 1회 설정

### GitHub (레포 admin 권한 필요)
1. **Settings → Actions → General**
   - Actions 사용이 허용돼 있는지 확인합니다.
   - 외부 action(`appleboy/ssh-action`, `docker/*`) 사용이 허용돼 있는지 확인합니다.
   - org 정책으로 막혀 있으면 org owner 에게 요청합니다.
2. **Settings → Secrets and variables → Actions** 에 등록:

   | 이름 | 값 |
   |---|---|
   | `EC2_HOST` | EC2 퍼블릭 IP 또는 DNS |
   | `EC2_USER` | `ubuntu` (Ubuntu AMI) / `ec2-user` (Amazon Linux) |
   | `EC2_SSH_KEY` | `.pem` 파일 전체 내용 |
   | `APP_DIR` | EC2 안의 레포 경로 (예: `/home/ubuntu/wafers-core`) |
3. **Settings → Branches** (`main`, `develop`):
   - Require a pull request before merging
   - Require status checks to pass → `build` 선택

### EC2
1. Docker 와 compose plugin 을 설치하고, 사용자를 `docker` 그룹에 추가합니다. `curl` 이 있는지도 확인합니다.
2. `APP_DIR` 경로에 레포를 clone 합니다. private 레포라면 deploy key 를 등록합니다.
3. `.env` 를 작성합니다 (`.env.example` 참고).
4. `mkdir -p outputs/releases` 로 모델 릴리스 폴더를 만들어 둡니다(docker 가 먼저 만들면 root 소유라 적재 워크플로가 못 씀). 모델 데이터는 직접 올리지 않습니다. 아래 **모델 적재** 워크플로가 `outputs/releases/<버전>/` 을 채웁니다.
   - [과도기] 이전 코드로 롤백하면 init SQL 이 `outputs/db_export/*.csv`, `outputs/models/final_ensemble_manifest.json` 시드를 읽습니다. 5단계(API 버전 합성) 안정화 전까지 EC2 에서 지우지 않습니다.
5. 보안 그룹에서 22번 포트를 엽니다. Actions 러너 IP 가 유동적이므로 키 인증으로 보호합니다.

## 수동 실행 (Actions 탭 → Deploy → Run workflow)
> 버튼은 `deploy.yml` 이 main 에 올라간 뒤에 나타납니다.

- **재배포**: 옵션 없이 실행합니다. 브랜치를 고르면 그 브랜치의 커밋이 배포됩니다.
- **DB 재초기화**: `db/sql/*.sql` 스키마를 바꿨을 때 사용합니다.
  - `reset_db` 를 체크하고 `confirm` 에 `RESET` 을 입력해야 실행됩니다.
  - 실행 전 `pg_dump` 백업이 `APP_DIR/../wafers-backups/날짜.sql` 에 저장되고, `down -v` 로 볼륨을 지운 뒤 init SQL 로 빈 테이블을 만듭니다.
  - 이어서 EC2 의 `outputs/releases/` 에 있는 모든 릴리스를 부모 먼저 순서로 다시 적재합니다(`load_release --all --if-empty`). 적재가 실패하면 배포 실패로 보고 롤백·백업 복구합니다.
  - 대시보드 수동 전환 이력(`model_deployments` 의 `source=manual`)은 릴리스에 없으므로 재초기화하면 사라집니다. 필요하면 백업에서 복구합니다.

## 모델 적재 (Actions 탭 → Load model, 또는 로컬 publish 스크립트)
> 버튼과 `gh workflow run` 은 `load-model.yml` 이 main 에 올라간 뒤부터 동작합니다.

로컬에서 한 줄로 실행합니다 (`gh` CLI 설치·`gh auth login` 필요, Windows: `winget install GitHub.cli`):
```bash
python ml/scripts/publish_release.py --version <버전> --dry-run   # 업로드 → EC2 전송 → 시험 적재 후 되돌림
python ml/scripts/publish_release.py --version <버전>             # 실제 적재
```
- 업로드: `outputs/releases/<버전>/` 을 `<버전>.tar.gz` 로 묶어 GitHub Release `model-<버전>` 에 첨부합니다. 같은 태그에 내용이 다른 파일이 이미 있으면 거부합니다(`--replace-asset` 로만 교체).
- 워크플로: 러너가 첨부 파일을 받아 압축 경로·`SHA256SUMS` 를 검증 → EC2 로 scp → 임시 폴더(`outputs/releases/.incoming-<실행번호>`)에 풀어 **시험 적재(dry-run)** → `dry_run=false` 면 제자리로 옮겨 실제 적재. 실패하면 이전 릴리스 폴더를 되돌리고 DB 는 적재기 트랜잭션이 되돌립니다.
- `deploy.yml` 과 같은 동시 실행 그룹(`deploy-prod`, 적재 작업 단위)이라 배포와 겹치지 않습니다. `retrain.yml` 이 `workflow_call` 로 호출해도 같습니다.
- 접속 키는 GitHub Secrets 에만 있습니다. 실행 기록(누가·언제·어떤 버전)은 Actions 이력과 DB `model_events`(`actor=gh:<계정>`)에 남습니다.
- 수동 실행 입력: `version`, `dry_run`(기본 true), `force`(같은 버전 이름에 다른 모델 묶음 교체).

### 첫 도입 순서 (시드 → 릴리스 전환, 1회)
1. 로컬에서 기준 버전 릴리스를 만들고 업로드만 해 둡니다: `python ml/scripts/publish_release.py --version <기준 버전> --no-load`
2. 이 변경을 main 에 머지하고 **Deploy 를 `reset_db` 로 수동 실행**합니다 (스키마가 바뀌어 필수). EC2 에 릴리스가 아직 없으므로 DB 는 빈 상태로 뜹니다.
3. **Load model** 을 `version=<기준 버전>`, `dry_run=true` 로 실행해 확인한 뒤 `dry_run=false` 로 다시 실행합니다. 2~3 사이에는 대시보드가 비어 있습니다.
4. 재학습 버전(`run_cycles.py` 결과)은 **부모부터** 차례로 적재합니다 (예: v1.0 → v1.1 → v1.2). 부모가 DB 에 없으면 적재기가 거부합니다.
5. t3.micro(1GB) 확인: 첫 적재 중·후 `free -h`, `docker stats --no-stream`, `docker inspect wafers-api wafers-db --format '{{.Name}} OOMKilled={{.State.OOMKilled}}'`. 적재가 죽거나 OOMKilled 면 swap(1~2GB)을 추가하고 다시 적재합니다 (적재는 한 트랜잭션이라 반쯤 들어가지 않음).

## 주기 자동 재학습 (Actions 탭 → Retrain (scheduled))
학습은 GitHub 러너(공개 저장소 4코어·16GB)에서, EC2 는 적재만 합니다. 세부: [ml/mlops/README.md](../ml/mlops/README.md#주기-자동-재학습-githubworkflowsretrainyml-mlscriptsretrain_nextpy)
- 주기: 매월 1일 00:00 KST. **EC2 cron** 이 [ops/ec2/trigger-retrain.sh](../ops/ec2/trigger-retrain.sh) 로 GitHub API 에 실행을 요청합니다(workflow_dispatch, develop). GitHub `schedule` 은 시각 보장이 없고 이 저장소에서 실제로 실행되지 않아 쓰지 않습니다. 둘을 함께 두면 같은 날 두 번 돌아 사이클 2개가 진행되므로 `retrain.yml` 에는 schedule 이 없습니다.
- 실행 1회 = 다음 재생 사이클 하나(데이터 시간 약 6주). 끝난 뒤의 실행은 "할 일 없음"으로 바로 끝납니다.
- 수동 실행: Actions → Retrain (scheduled) → Run workflow. 워크플로는 기본 브랜치(develop) 파일로 돕니다. 적재는 `production` Environment 의 EC2 Secrets 를 `secrets: inherit` 로 씁니다.

### EC2 cron 설치 (1회)
1. 토큰: GitHub → Settings → Developer settings → Fine-grained tokens. Resource owner `posco-knda-da3-wafers`, 저장소 `wafers-core` 만, 권한 **Actions: Read and write** 만. 만료는 운영 기간에 맞춰(만료되면 로그에 `HTTP 401`, 재발급 후 같은 파일에 덮어쓰기).
2. EC2 에 토큰 저장(화면·기록에 남지 않게):
   `mkdir -p ~/.config/wafers && read -rs T && printf %s "$T" > ~/.config/wafers/retrain-token && chmod 600 ~/.config/wafers/retrain-token && unset T`
3. 스크립트 복사(로컬): `scp -i <pem> ops/ec2/trigger-retrain.sh ubuntu@<EC2>:bin/trigger-retrain.sh` → EC2 `chmod 755 ~/bin/trigger-retrain.sh`
4. `crontab -e` 에 한 줄(EC2 는 UTC): `0 15 28-31 * * /home/ubuntu/bin/trigger-retrain.sh --kst-first-only # wafers-retrain`
   28~31일 15:00 UTC 에 깨어나 한국 날짜가 1일일 때만 요청합니다.
- 기록: `~/wafers-retrain-trigger.log` (`요청 성공 (HTTP 204)` / 실패 코드).
- 끄기: `crontab -l | grep -v wafers-retrain | crontab -`

### 준비와 첫 시연 순서
1. 로컬(gh 로그인): `python ml/scripts/retrain_next.py upload-data` → Release `mlops-data-v1` 에 원천 데이터 업로드(1회).
2. 기준 버전 업로드: `python ml/scripts/publish_release.py --version cooling_3h12h_v1.0 --no-load` (3시간·12시간 모델, 승격 예산 2.0/주. 자동 재학습 기준 = `retrain_next.py` 의 `BASE_VERSION`).
3. main 머지 → Deploy(`reset_db`) → Load model 로 **v1.0 만** 적재. v1.1·v1.2 는 손으로 올리지 않습니다(자동 재학습이 만듭니다. 같은 이름의 다른 파일이 이미 있으면 업로드가 거부됨).
4. Actions → Retrain (scheduled) → Run workflow: v1.1 생성·판정 → 업로드 → EC2 적재. 실행 요약(Summary)에 판정 결과가 남습니다.
5. 자동 실행 확인(선택): EC2 crontab 에 몇 분 뒤 시각의 1회 줄을 추가(`분 시 일 월 * /home/ubuntu/bin/trigger-retrain.sh # wafers-test`, UTC) → 그 시각에 다음 버전이 사람 없이 생성·적재 → 확인 후 `crontab -l | grep -v wafers-test | crontab -` 로 삭제.
6. 대시보드 모델 정보 창에서 v1.1·v1.2(판정·사유) 확인 → 강제 전환 시연.
- 처음부터 다시: Release `mlops-state`, `model-cooling_3h12h_v1.1`, `model-cooling_3h12h_v1.2` 를 지우고, EC2 의 `outputs/releases/cooling_3h12h_v1.1`·`v1.2` 폴더도 지운 뒤(재초기화가 폴더의 모든 릴리스를 다시 적재함) Deploy(`reset_db`) → 4부터.
- 기준 모델을 바꿀 때(예: 6h24h `d0_unweighted` → 3h12h `cooling_3h12h`): `mlops-state` 삭제(계획이 달라 그대로면 재학습이 거부됨), EC2 `outputs/releases/` 의 이전 기준 계열 폴더를 백업 위치로 옮김(재초기화 때 두 기준이 함께 활성되지 않게) → 2부터.

## 모델 버전 전환 (대시보드)
대시보드 모델 정보 창에서 `POST /api/v1/models/{버전}/activate` 로 전환·롤백합니다 (규칙: [MLOPS_RELEASE.md](MLOPS_RELEASE.md#버전-전환-post-apiv1modelsversionactivate)).
- core `.env`: `MLOPS_CONTROL_ENABLED=true`, `MLOPS_CONTROL_TOKEN=<임의의 긴 값>` → `docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d api` 로 반영.
- 대시보드 `.env`(wafers-dashboard 레포 APP_DIR): `MLOPS_CONTROL_TOKEN=<core 와 같은 값>` → `docker compose up -d --force-recreate web`. Nginx 가 전환 요청에만 이 토큰을 붙이며 브라우저에는 노출되지 않습니다.
- 두 값이 다르면 전환이 403 `invalid_control_token`, core 가 꺼져 있으면 403 `mlops_control_disabled`.
- 확인(모델은 안 바뀜): `curl -s -X POST http://127.0.0.1/api/v1/models/no_such_version/activate -H 'Content-Type: application/json' -d '{}'` → `model_version_not_registered` 면 정상.
- 대시보드 Nginx 는 팀 내부 접근 전제로 `/api/` 에 POST·PUT·DELETE 를 허용합니다. **보안 그룹에서 대시보드 포트를 팀 IP 로 제한**하고, 외부 공개 전에는 대시보드 `deploy/nginx.conf.template` 를 GET 전용으로 되돌립니다.

## 백업 복구
롤백은 코드만 되돌립니다. 재초기화로 지운 데이터는 백업 파일로 직접 복구합니다.
```bash
cd $APP_DIR
docker compose -f docker-compose.yml -f docker-compose.prod.yml exec -T db \
  sh -c 'psql -U "$POSTGRES_USER" "$POSTGRES_DB"' < ../wafers-backups/<파일>.sql
```
기존 테이블과 충돌하므로, 빈 DB 에 복구하거나 필요한 테이블을 먼저 비운 뒤 실행합니다.
