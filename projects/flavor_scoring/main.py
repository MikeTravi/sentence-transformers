import numpy as np
import pandas as pd
from flavor_scorer import FlavorScorer

def scorer():
    scorer = FlavorScorer()
    tasting_note_df = pd.read_csv('tasting_notes.csv')
    flavor_df = pd.read_csv("flavor.csv")
    tasting_note_id = tasting_note_df.iloc[2]
    flavor = flavor_df.iloc[:, 1:8]
    tasting_score = scorer.calculate_tasting_score(tasting_note_id, flavor)
    return (tasting_score)

if __name__ == '__main__':
    print(scorer())


# See PyCharm help at https://www.jetbrains.com/help/pycharm/
