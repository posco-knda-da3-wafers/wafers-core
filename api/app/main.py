from fastapi import FastAPI

app = FastAPI(title="Wafers API")


@app.get("/health")
def health():
    return {"status": "good"}
