# wafers-core
ML, API

> 처음 시작한다면 **[개발 환경 세팅 매뉴얼](docs/SETUP.md)** (clone → 가상환경 → Docker → API 테스트)을 따라 하세요.
>
> EC2 자동 배포(GitHub Actions)는 **[CI/CD 문서](docs/CICD.md)** 를 참고하세요.
>
> ML 학습·추론과 경량 MLOps 프로토타입 실행은 **[ML 안내](ml/README.md)** · **[MLOps 안내](ml/mlops/README.md)** 를 참고하세요.

## Conda 환경 세팅
`wafers-core` 폴더에서 아래 명령어를 실행합니다. (Windows는 Anaconda Prompt 사용)

```
conda env create -f environment.yml
conda activate wafers
```

- `wafers`라는 가상환경이 Python 3.12로 만들어지고, `requirements.txt`의 라이브러리가 자동으로 설치됩니다.
- 설치되는 라이브러리: numpy, pandas, scikit-learn, matplotlib, seaborn, notebook, ipykernel, fastapi, uvicorn
- 이미 `wafers` 환경이 있다면 `conda env update -f environment.yml`로 갱신합니다.
- 라이브러리를 추가하거나 버전을 바꿀 때는 `requirements.txt`만 수정합니다.
