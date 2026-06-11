import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import NMF
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.sparse import csr_matrix


class ContentBasedRecommender:
    def __init__(self, whisky_df):
        self.whisky_df = whisky_df
        self.vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
        self.tfidf_matrix = None
        self.similarity_matrix = None
        self.flavor_vocabulary = None
        self.flavor_profile_matrix = None

    def fit(self):
        self.tfidf_matrix = self.vectorizer.fit_transform(self.whisky_df['notes'])
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)
        self._build_flavor_profiles()
        return self

    def _build_flavor_profiles(self):
        all_flavors = set()
        for notes in self.whisky_df['notes']:
            flavors = notes.lower().split()
            all_flavors.update(flavors)

        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been', 'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'what', 'which', 'who', 'whom', 'whose', 'where', 'when', 'why', 'how', 'all', 'each', 'every', 'both', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', 'should', 'now'}
        all_flavors = all_flavors - stop_words
        self.flavor_vocabulary = sorted(list(all_flavors))

        self.flavor_profile_matrix = np.zeros((len(self.whisky_df), len(self.flavor_vocabulary)))
        for idx, notes in enumerate(self.whisky_df['notes']):
            flavors = notes.lower().split()
            for flavor in flavors:
                if flavor in self.flavor_vocabulary:
                    flavor_idx = self.flavor_vocabulary.index(flavor)
                    self.flavor_profile_matrix[idx, flavor_idx] = 1

    def recommend(self, whisky_name, n_recommendations=5):
        whisky_idx = self.whisky_df[self.whisky_df['name'] == whisky_name].index[0]
        similarity_scores = list(enumerate(self.similarity_matrix[whisky_idx]))
        similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
        recommendations = similarity_scores[1:n_recommendations+1]

        result = []
        for idx, score in recommendations:
            result.append({
                'whisky': self.whisky_df.iloc[idx]['name'],
                'similarity_score': score,
                'notes': self.whisky_df.iloc[idx]['notes']
            })
        return pd.DataFrame(result)

    def recommend_from_preferences(self, user_preferences, n_recommendations=5):
        if isinstance(user_preferences, dict):
            return self._recommend_from_numeric_scores(user_preferences, n_recommendations)
        else:
            return self._recommend_from_text(user_preferences, n_recommendations)

    def _recommend_from_text(self, user_preferences, n_recommendations):
        user_vector = self.vectorizer.transform([user_preferences])
        similarities = cosine_similarity(user_vector, self.tfidf_matrix)[0]
        similarity_scores = list(enumerate(similarities))
        similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
        top_recommendations = similarity_scores[:n_recommendations]

        result = []
        for idx, score in top_recommendations:
            result.append({
                'whisky': self.whisky_df.iloc[idx]['name'],
                'similarity_score': score,
                'notes': self.whisky_df.iloc[idx]['notes']
            })
        return pd.DataFrame(result)

    def _recommend_from_numeric_scores(self, user_flavor_scores, n_recommendations):
        user_vector = np.zeros(len(self.flavor_vocabulary))
        for flavor, score in user_flavor_scores.items():
            flavor_lower = flavor.lower()
            if flavor_lower in self.flavor_vocabulary:
                flavor_idx = self.flavor_vocabulary.index(flavor_lower)
                normalized_score = (score - 1) / 254.0
                user_vector[flavor_idx] = normalized_score

        user_norm = np.linalg.norm(user_vector)
        if user_norm > 0:
            user_vector = user_vector / user_norm

        whisky_norms = np.linalg.norm(self.flavor_profile_matrix, axis=1, keepdims=True)
        whisky_norms[whisky_norms == 0] = 1
        normalized_whisky_profiles = self.flavor_profile_matrix / whisky_norms

        similarities = np.dot(normalized_whisky_profiles, user_vector)
        similarity_scores = list(enumerate(similarities))
        similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
        top_recommendations = similarity_scores[:n_recommendations]

        result = []
        for idx, score in top_recommendations:
            result.append({
                'whisky': self.whisky_df.iloc[idx]['name'],
                'similarity_score': score,
                'notes': self.whisky_df.iloc[idx]['notes']
            })
        return pd.DataFrame(result)

    def get_available_flavors(self):
        return self.flavor_vocabulary.copy()


class CollaborativeFilteringRecommender:
    def __init__(self, n_components=5, random_state=42):
        self.n_components = n_components
        self.model = NMF(n_components=n_components, random_state=random_state, max_iter=1000)
        self.user_features = None
        self.whisky_features = None
        self.user_whisky_matrix = None
        self.user_index = None
        self.whisky_index = None

    def fit(self, ratings_df):
        self.user_whisky_matrix = ratings_df.pivot_table(
            index='user', columns='whisky', values='rating', fill_value=0
        )
        self.user_index = self.user_whisky_matrix.index
        self.whisky_index = self.user_whisky_matrix.columns

        matrix_sparse = csr_matrix(self.user_whisky_matrix.values)
        W = self.model.fit_transform(matrix_sparse)
        H = self.model.components_

        self.user_features = W
        self.whisky_features = H.T
        return self

    def predict_rating(self, user, whisky):
        user_idx = self.user_index.get_loc(user)
        whisky_idx = self.whisky_index.get_loc(whisky)
        rating = np.dot(self.user_features[user_idx], self.whisky_features[whisky_idx])
        return max(0, min(5, rating))

    def recommend_for_user(self, user, n_recommendations=5, exclude_rated=True):
        user_idx = self.user_index.get_loc(user)
        predicted_ratings = np.dot(self.user_features[user_idx], self.whisky_features.T)

        recommendations = pd.DataFrame({
            'whisky': self.whisky_index,
            'predicted_rating': predicted_ratings
        })

        if exclude_rated:
            rated_whiskies = self.user_whisky_matrix.loc[user][
                self.user_whisky_matrix.loc[user] > 0
            ].index.tolist()
            recommendations = recommendations[~recommendations['whisky'].isin(rated_whiskies)]

        recommendations = recommendations.sort_values('predicted_rating', ascending=False)
        return recommendations.head(n_recommendations)

    def evaluate(self, test_ratings):
        predictions = []
        actuals = []

        for _, row in test_ratings.iterrows():
            try:
                pred = self.predict_rating(row['user'], row['whisky'])
                predictions.append(pred)
                actuals.append(row['rating'])
            except (KeyError, ValueError):
                continue

        if len(predictions) == 0:
            return None

        mse = mean_squared_error(actuals, predictions)
        mae = mean_absolute_error(actuals, predictions)
        rmse = np.sqrt(mse)

        return {'RMSE': rmse, 'MAE': mae, 'MSE': mse}


class HybridRecommender:
    def __init__(self, content_model, collab_model, alpha=0.5):
        self.content_model = content_model
        self.collab_model = collab_model
        self.alpha = alpha

    def recommend_for_user(self, user, n_recommendations=5, exclude_rated=True):
        collab_recs = self.collab_model.recommend_for_user(user, n_recommendations=20, exclude_rated=exclude_rated)
        user_ratings = self.collab_model.user_whisky_matrix.loc[user]
        top_rated = user_ratings[user_ratings > 0].sort_values(ascending=False).head(3)

        if len(top_rated) == 0:
            return collab_recs.head(n_recommendations)

        content_scores = {}
        for whisky, rating in top_rated.items():
            similar = self.content_model.recommend(whisky, n_recommendations=10)
            for _, row in similar.iterrows():
                if row['whisky'] not in top_rated.index:
                    if row['whisky'] not in content_scores:
                        content_scores[row['whisky']] = 0
                    content_scores[row['whisky']] += row['similarity_score'] * rating

        if content_scores:
            max_content = max(content_scores.values())
            if max_content > 0:
                content_scores = {k: v/max_content * 5 for k, v in content_scores.items()}

        hybrid_scores = {}
        for _, row in collab_recs.iterrows():
            hybrid_scores[row['whisky']] = (1 - self.alpha) * row['predicted_rating']

        for whisky, score in content_scores.items():
            if whisky in hybrid_scores:
                hybrid_scores[whisky] += self.alpha * score
            else:
                hybrid_scores[whisky] = self.alpha * score

        sorted_recs = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
        result = pd.DataFrame({
            'whisky': [w for w, _ in sorted_recs[:n_recommendations]],
            'hybrid_score': [s for _, s in sorted_recs[:n_recommendations]]
        })

        return result
