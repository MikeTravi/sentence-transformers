import pickle
from pathlib import Path
import pandas as pd
from ml_models.models import ContentBasedRecommender, CollaborativeFilteringRecommender, HybridRecommender


def load_data(whiskies_csv, ratings_csv):
    """Load whisky and ratings data from CSV files"""
    whisky_df = pd.read_csv(whiskies_csv)
    ratings_df = pd.read_csv(ratings_csv)
    return whisky_df, ratings_df


def train_models(whisky_df, ratings_df, output_dir='models'):
    """Train all models and save them to disk"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Train content-based model
    content_model = ContentBasedRecommender(whisky_df)
    content_model.fit()
    with open(output_path / 'content_model.pkl', 'wb') as f:
        pickle.dump(content_model, f)
    print(f"✓ Content-based model saved to {output_path / 'content_model.pkl'}")

    # Train collaborative filtering model
    collab_model = CollaborativeFilteringRecommender(n_components=5)
    collab_model.fit(ratings_df)
    with open(output_path / 'collab_model.pkl', 'wb') as f:
        pickle.dump(collab_model, f)
    print(f"✓ Collaborative filtering model saved to {output_path / 'collab_model.pkl'}")

    # Train hybrid model
    hybrid_model = HybridRecommender(content_model, collab_model, alpha=0.8)
    with open(output_path / 'hybrid_model.pkl', 'wb') as f:
        pickle.dump(hybrid_model, f)
    print(f"✓ Hybrid model saved to {output_path / 'hybrid_model.pkl'}")

    return content_model, collab_model, hybrid_model


def load_models(model_dir='models'):
    """Load pre-trained models from disk"""
    model_path = Path(model_dir)

    with open(model_path / 'content_model.pkl', 'rb') as f:
        content_model = pickle.load(f)

    with open(model_path / 'collab_model.pkl', 'rb') as f:
        collab_model = pickle.load(f)

    with open(model_path / 'hybrid_model.pkl', 'rb') as f:
        hybrid_model = pickle.load(f)

    return content_model, collab_model, hybrid_model
