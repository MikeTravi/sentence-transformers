# Models in Whisky Recommender Notebook

## Summary of All Models

Your notebook contains **5 main recommendation models**, each with different approaches, inputs, and outputs:

---

## 1. ContentBasedRecommender

**Type:** Content-Based Filtering (Similarity-based)

**Algorithm:** TF-IDF Vectorization + Cosine Similarity

**Input:**
- Training: `whisky_df` (DataFrame with whisky names and tasting notes)
- Prediction: 
  - `whisky_name` (string) - for similar whisky recommendations
  - OR `user_preferences` (string or dict) - text description or flavor scores (1-255)

**Output:**
- `similarity_score` (0-1) - cosine similarity score
- `whisky` - recommended whisky name
- `notes` - tasting notes

**Key Methods:**
- `recommend(whisky_name, n_recommendations=5)` - Find similar whiskies
- `recommend_from_preferences(user_preferences, n_recommendations=5)` - Recommend from text or flavor scores

**Use Case:** Find whiskies similar to a given whisky or matching user's flavor preferences

---

## 2. CollaborativeFilteringRecommender

**Type:** Collaborative Filtering (Matrix Factorization)

**Algorithm:** Non-negative Matrix Factorization (NMF)

**Input:**
- Training: `ratings_df` (DataFrame with columns: user, whisky, rating)
- Prediction: `user` (string) - user ID

**Output:**
- `predicted_rating` (0-5) - predicted rating score
- `whisky` - recommended whisky name

**Key Methods:**
- `recommend_for_user(user, n_recommendations=5)` - Get top recommendations for a user
- `predict_rating(user, whisky)` - Predict rating for specific user-whisky pair

**Use Case:** Recommend based on similar users' preferences (collaborative filtering)

---

## 3. HybridRecommender

**Type:** Hybrid (Combines Content-Based + Collaborative)

**Algorithm:** Weighted combination of ContentBasedRecommender and CollaborativeFilteringRecommender

**Input:**
- Training: Requires both `content_model` and `collab_model` to be pre-trained
- Prediction: `user` (string) - user ID
- Parameter: `alpha` (0-1) - weight for content-based (1-alpha for collaborative)

**Output:**
- `hybrid_score` (0-5) - combined score
- `whisky` - recommended whisky name

**Key Methods:**
- `recommend_for_user(user, n_recommendations=5)` - Get hybrid recommendations

**Use Case:** Best of both worlds - combines content similarity with collaborative filtering

---

## 4. FlavorProfilePredictor ⭐ (Main Model for Flavor Scores)

**Type:** Probability Prediction (Classification)

**Algorithm:** XGBoost Classifier (or Logistic Regression)

**Input:**
- Training: 
  - `ratings_df` (DataFrame with user, whisky, rating)
  - `whisky_df` (DataFrame with whisky information)
  - Optional: `user_flavor_profiles` (dict mapping user -> flavor_scores)
- Prediction: 
  - `user_flavor_scores` (dict) - flavor names mapped to scores (1-255 scale)
  - `whisky_df` (DataFrame)

**Output:**
- `probability` (0-1) - **probability that user will like the whisky**
- `whisky` - whisky name
- `notes` - tasting notes

**Key Methods:**
- `predict_probability(user_flavor_scores, whisky_df)` - Get probabilities for all whiskies
- `recommend(user_flavor_scores, whisky_df, n_recommendations=5)` - Get top 5 by highest probability

**Use Case:** **Primary model for flavor profile-based recommendations** - outputs interpretable probability scores (e.g., "85% chance you'll like this")

**Features Used:**
- Flavor alignment (dot product, cosine similarity)
- Individual flavor matches
- Flavor intensity alignment
- Whisky characteristics
- Whisky popularity

---

## 5. XGBoostRecommender

**Type:** Gradient Boosting (Regression)

**Algorithm:** XGBoost Regressor

**Input:**
- Training:
  - `ratings_df` (DataFrame with user, whisky, rating)
  - `whisky_df` (DataFrame with whisky information)
- Prediction:
  - `user` (string) - for user-based recommendations
  - OR `user_flavor_scores` (dict) - flavor scores (1-255) for flavor-based predictions

**Output:**
- `predicted_rating` (0-5) - predicted rating score
- `whisky` - whisky name
- `notes` - tasting notes (when using flavor scores)

**Key Methods:**
- `recommend_for_user(user, whisky_df, n_recommendations=5)` - Recommendations for a user
- `recommend_from_flavor_scores(user_flavor_scores, whisky_df, n_recommendations=5)` - Predictions from flavor scores
- `predict_from_flavor_scores(user_flavor_scores, whisky_df)` - Get all predictions

**Use Case:** Advanced model combining collaborative and content features for rating predictions

**Features Used:**
- User statistical features (avg rating, count, std dev, max, min)
- Whisky statistical features
- User-whisky interaction features
- Flavor similarity between user preferences and whisky profiles
- Content-based flavor presence indicators
- Flavor profile statistics

---

## Model Comparison Table

| Model | Input Type | Output Type | Output Range | Best For |
|-------|-----------|-------------|--------------|----------|
| **ContentBasedRecommender** | Whisky name or text/flavor scores | Similarity score | 0-1 | Finding similar whiskies |
| **CollaborativeFilteringRecommender** | User ID | Predicted rating | 0-5 | User-based recommendations |
| **HybridRecommender** | User ID | Hybrid score | 0-5 | Combined approach |
| **FlavorProfilePredictor** ⭐ | Flavor scores (1-255) | **Probability** | **0-1** | **Flavor-based recommendations** |
| **XGBoostRecommender** | User ID or flavor scores | Predicted rating | 0-5 | Advanced predictions |

---

## Recommended Usage for Flavor Scores

**For probability-based recommendations (what you requested):**
- Use **FlavorProfilePredictor** - outputs probability scores (0-1) that user will like each whisky
- Method: `recommend(user_flavor_scores, whisky_df, n_recommendations=5)`
- Returns top 5 whiskies with highest probabilities

**Example:**
```python
user_flavor_scores = {
    'smoky': 220,
    'peaty': 200,
    'vanilla': 180,
    'oak': 150
}

recommendations = flavor_predictor_xgb.recommend(user_flavor_scores, whisky_df, n_recommendations=5)
# Returns DataFrame with 'probability', 'whisky', 'notes' columns
# Sorted by highest probability first
```

---

## Key Differences

1. **Similarity vs Probability vs Rating:**
   - ContentBasedRecommender: Similarity scores (0-1, not directly interpretable)
   - FlavorProfilePredictor: **Probability scores (0-1, interpretable as % chance)**
   - XGBoostRecommender: Rating predictions (0-5, interpretable as expected rating)

2. **Input Requirements:**
   - Content/Collaborative/Hybrid: Need user ratings history
   - FlavorProfilePredictor/XGBoostRecommender: Can work with just flavor scores (1-255)

3. **Output Interpretability:**
   - **FlavorProfilePredictor** is most interpretable: "85% chance you'll like this whisky"
   - XGBoostRecommender: "Predicted rating: 4.2/5.0"
   - ContentBasedRecommender: "Similarity: 0.85" (less interpretable)

