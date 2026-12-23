# 개발 환경 세팅 매뉴얼

git clone부터 가상환경 구성, Docker(PostgreSQL + API) 기동, API 테스트까지의 절차입니다.
Windows + Docker Desktop 설치 완료를 전제로 합니다. 명령어는 PowerShell 또는 Anaconda Prompt 기준입니다.

## 버전

### v1.0.0 (26/11/30)

- 최초 작성
- Git clone, conda 가상환경(`wafers`) 세팅
- `.env` 생성, Docker Compose로 DB + API 기동
- API 테스트 (health, ingest, readings, 더미 데이터 적재)
- 종료/초기화 방법, 트러블슈팅

> 매뉴얼을 수정할 때는 이 문단 맨 위에 새 버전(`vX.Y.Z (YY/MM/DD)`)을 추가하고 작업 내용을 적습니다.

---

## 0. 사전 준비

아래 명령이 모두 버전을 출력해야 합니다. **Docker Desktop 앱은 실행 중**(좌측 하단 Engine running)이어야 합니다.

```powershell
git --version
conda --version
docker --version
docker compose version
```

## 1. 레포 받기 (Clone)

```powershell
git clone https://github.com/posco-knda-da3-wafers/wafers-core.git
cd wafers-core
```

- 기본 브랜치는 `main`입니다. 작업은 `main`에서 `feat/이름/작업명` 브랜치를 만들어 진행하고, PR 대상(base)은 `main`입니다.
  ```powershell
  git checkout -b feat/이름/작업명
  ```

## 2. Conda 가상환경 세팅

`wafers-core` 폴더에서 실행합니다. (Anaconda Prompt 권장)

```powershell
conda env create -f environment.yml
conda activate wafers
```

- Python 3.12 환경 `wafers`가 만들어지고 `requirements.txt`의 라이브러리가 함께 설치됩니다.
- 라이브러리가 바뀌었을 때 갱신: `conda env update -f environment.yml --prune`
- VS Code: 우측 하단(또는 `Ctrl+Shift+P` → *Python: Select Interpreter*)에서 `wafers`를 선택합니다.

## 3. .env 파일 만들기

DB 비밀번호와 포트 설정 파일입니다. `.env`는 Git에 올라가지 않으니 **커밋하지 마세요.**

```powershell
copy .env.example .env
```

`.env`를 열어 값을 수정합니다.

| 항목                  | 설명                                                                       |
| --------------------- | -------------------------------------------------------------------------- |
| `POSTGRES_PASSWORD` | `change_me`를 본인이 쓸 비밀번호로 변경                                  |
| `DB_PORT`           | 내 PC의 5432가 이미 사용 중이면 `5433` 등으로 변경                       |
| `API_PORT`          | 내 PC의 8000이 이미 사용 중이면 변경 (이후 주소의 8000도 같이 바꿔서 접속) |

> DB 데이터는 각자 PC의 Docker 볼륨에 저장되므로 팀원끼리 비밀번호가 달라도 됩니다.

## 4. Docker로 DB + API 실행

```powershell
docker compose up -d --build
```

첫 실행은 이미지 다운로드/빌드로 몇 분 걸릴 수 있습니다. 상태 확인:

```powershell
docker compose ps
```

- `wafers-db`: `healthy`, `wafers-api`: `running`(Up)이면 정상입니다.
- 로그 보기: `docker compose logs -f api` (종료는 `Ctrl+C`)
- `api/app` 코드를 수정하면 자동 반영(`--reload`)되어 재빌드가 필요 없습니다.
- `api/requirements.txt`를 수정했을 때만 `docker compose up -d --build`를 다시 실행합니다.

### 4-1. 모델 버전 데이터 적재

DB 는 빈 테이블로 뜹니다. 예측·경보는 `outputs/releases/<버전>/` 릴리스를 적재해야 화면에 나옵니다(형식: [MLOPS_RELEASE.md](MLOPS_RELEASE.md)).

```powershell
# 원천 데이터 받기 (한 번만, 약 1.6GB, gh 로그인 필요, 약 1분 소요)
gh release download mlops-data-v1 --dir ml/data/interim

# 기준 버전(3시간·12시간) 릴리스 만들기 (한 번만, 약 6분 소요)
python ml/scripts/01_train.py --save-fold-cache-dir outputs/fold_cache --evaluate
python ml/scripts/02_evaluate.py --fold-cache-dir outputs/fold_cache --with-ci --out-json outputs/eval.json
python ml/scripts/04_export_for_db.py --fold-cache-dir outputs/fold_cache --out-dir outputs/db_export
python ml/scripts/package_release.py --version cooling_3h12h_v1.0 --bundle outputs/models --export outputs/db_export --available-from 0.70 --status active --deploy-from-first-prediction

# 적재 (DB 가 비어 있을 때만 적재, 배포와 같은 명령)
docker compose exec -T api python -m app.jobs.load_release --all /app/releases --if-empty --wait-db 120
```

- 로컬 DB 는 메모리(tmpfs)라 `db` 컨테이너를 다시 띄울 때마다 적재 명령을 다시 실행합니다.
- 버전 하나만 시험 적재: `python ml/scripts/publish_release.py --version <버전> --target local --dry-run`
- 여러 버전을 함께 적재해도 화면은 시각별 활성 버전 값만 이어 붙여 보여 줍니다(`model_deployments`).

## 5. API 테스트

아래 주소의 포트는 `.env`의 `API_PORT`(기본 8000) 기준입니다.

### 5-1. 브라우저 (Swagger UI)

http://localhost:8000/docs 에서 각 API를 펼쳐 **Try it out → Execute**로 바로 실행할 수 있습니다.

### 5-2. 서버/DB 상태 확인

```powershell
curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/health/db
```

기대 결과:

```json
{"status":"good"}
{"status":"ok","database":"connected"}
```

## 6. 종료 / 초기화

| 목적                                | 명령                       |
| ----------------------------------- | -------------------------- |
| 잠시 중지 (데이터 유지)             | `docker compose stop`    |
| 다시 시작                           | `docker compose start`   |
| 컨테이너 삭제 (데이터 유지)         | `docker compose down`    |
| **DB 데이터까지 완전 초기화** | `docker compose down -v` |

> `down -v`는 저장된 DB 데이터가 모두 삭제됩니다.

## 7. 트러블슈팅

| 증상                                                             | 원인 / 해결                                                                                   |
| ---------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `error during connect` / `docker daemon is not running`      | Docker Desktop 앱이 꺼져 있음 → 실행 후 Engine running 확인                                  |
| `port is already allocated` / `bind: address already in use` | 포트 충돌 → `.env`의 `DB_PORT` 또는 `API_PORT` 변경 후 `docker compose up -d`        |
| 변수가 비어 있다는 경고, DB 접속 실패                            | `.env` 파일이 없음/오타 → 3단계 다시 진행                                                  |
| `/health/db`가 503                                             | DB가 아직 기동 중이면 잠시 후 재시도. `docker compose logs db`로 확인                       |
| `.env`의 비밀번호를 바꿨는데 DB 접속 실패                      | 기존 볼륨에 이전 비밀번호가 남아 있음 → `docker compose down -v` 후 다시 `up -d --build` |
| `conda activate wafers`가 안 됨                                | PowerShell 대신 Anaconda Prompt 사용, 또는 `conda init powershell` 후 터미널 재시작         |
| 라이브러리 import 오류                                           | `conda env update -f environment.yml --prune` 후 VS Code 인터프리터가 `wafers`인지 확인   |
