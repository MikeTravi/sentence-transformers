from fastapi import FastAPI

app = FastAPI(title="Nova Whisky Recommender")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/recommend")
def recommend(whisky: str = None, n: int = 5):
    # Full recommendation requires trained models from whisky_recommender.ipynb
    return {"whisky": whisky, "n": n, "recommendations": []}
