import os

import pandas as pd
from fastapi import FastAPI, HTTPException

from flavor_scorer import FlavorScorer

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
app = FastAPI(title="Flavor Scoring Service")
scorer = FlavorScorer()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score")
def score(tasting_note: dict):
    try:
        flavor_df = pd.read_csv(os.path.join(DATA_DIR, "flavor.csv"))
        flavor = flavor_df.iloc[:, 1:8]
        note = pd.Series(tasting_note)
        result = scorer.calculate_tasting_score(note, flavor)
        return {
            "sweet": round(float(result[0]), 3),
            "sour": round(float(result[1]), 3),
            "salt": round(float(result[2]), 3),
            "bitter": round(float(result[3]), 3),
            "umami": round(float(result[4]), 3),
            "oleo": round(float(result[5]), 3),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
