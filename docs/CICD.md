# CI/CD (GitHub Actions → EC2)

## 흐름
```
feat/* → develop PR   → CI(ci.yml): API 이미지 빌드 + compose 문법 검증
develop → main PR     → CI
main 머지(push)       → 배포(deploy.yml): EC2 SSH → 코드 갱신 → compose up -d --build → /health/db 확인
                                         └ 실패 시 이전 커밋으로 자동 롤백, 워크플로는 실패로 표시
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
4. `outputs/db_export/*.csv` 와 `outputs/models/final_ensemble_manifest.json` 을 업로드합니다.
5. 보안 그룹에서 22번 포트를 엽니다. Actions 러너 IP 가 유동적이므로 키 인증으로 보호합니다.

## 수동 실행 (Actions 탭 → Deploy → Run workflow)
> 버튼은 `deploy.yml` 이 main 에 올라간 뒤에 나타납니다.

- **재배포**: 옵션 없이 실행합니다. 브랜치를 고르면 그 브랜치의 커밋이 배포됩니다.
- **DB 재초기화**: `db/sql/*.sql` 이나 `outputs/` 의 CSV·manifest 를 바꿨을 때 사용합니다.
  - `reset_db` 를 체크하고 `confirm` 에 `RESET` 을 입력해야 실행됩니다.
  - 실행 전 `pg_dump` 백업이 `APP_DIR/../wafers-backups/날짜.sql` 에 저장되고, `down -v` 로 볼륨을 지운 뒤 다시 적재합니다.
  - 새 CSV 는 먼저 EC2 의 `outputs/` 에 올려둬야 합니다. git 에 없는 파일이라 Actions 가 옮겨주지 않습니다.

## 백업 복구
롤백은 코드만 되돌립니다. 재초기화로 지운 데이터는 백업 파일로 직접 복구합니다.
```bash
cd $APP_DIR
docker compose -f docker-compose.yml -f docker-compose.prod.yml exec -T db \
  sh -c 'psql -U "$POSTGRES_USER" "$POSTGRES_DB"' < ../wafers-backups/<파일>.sql
```
기존 테이블과 충돌하므로, 빈 DB 에 복구하거나 필요한 테이블을 먼저 비운 뒤 실행합니다.
