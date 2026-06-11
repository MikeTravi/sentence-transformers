import unittest
import tempfile
import pandas as pd
import numpy as np
from pathlib import Path
from ml_models import ContentBasedRecommender, CollaborativeFilteringRecommender, HybridRecommender
from ml_models.train import train_models, load_models, load_data


class TestContentBasedRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Create sample whisky data for all tests"""
        cls.whisky_data = [
            {"name": "Macallan 18", "notes": "rich sherry oak vanilla honey"},
            {"name": "Lagavulin 16", "notes": "smoky peaty iodine sea salt"},
            {"name": "Glenfiddich 12", "notes": "fresh pear apple honey vanilla"},
            {"name": "Ardbeg Uigeadail", "notes": "intense peat smoke bacon vanilla"},
            {"name": "Glenmorangie 10", "notes": "citrus vanilla honey oak"},
        ]
        cls.whisky_df = pd.DataFrame(cls.whisky_data)

    def setUp(self):
        """Initialize model for each test"""
        self.model = ContentBasedRecommender(self.whisky_df)
        self.model.fit()

    def test_model_initialization(self):
        """Test that model initializes correctly"""
        self.assertIsNotNone(self.model.tfidf_matrix)
        self.assertIsNotNone(self.model.similarity_matrix)

    def test_model_fit(self):
        """Test that model fit creates proper matrices"""
        self.assertEqual(self.model.tfidf_matrix.shape[0], len(self.whisky_df))
        self.assertEqual(self.model.similarity_matrix.shape, (len(self.whisky_df), len(self.whisky_df)))

    def test_flavor_profiles_built(self):
        """Test that flavor profiles are correctly built"""
        self.assertIsNotNone(self.model.flavor_vocabulary)
        self.assertIsNotNone(self.model.flavor_profile_matrix)
        self.assertGreater(len(self.model.flavor_vocabulary), 0)
        self.assertEqual(self.model.flavor_profile_matrix.shape[0], len(self.whisky_df))

    def test_recommend_basic(self):
        """Test basic recommendation functionality"""
        recs = self.model.recommend("Macallan 18", n_recommendations=3)
        
        self.assertEqual(len(recs), 3)
        self.assertTrue(all(col in recs.columns for col in ['whisky', 'similarity_score', 'notes']))
        self.assertNotIn("Macallan 18", recs['whisky'].values)

    def test_recommend_invalid_whisky(self):
        """Test recommendation with invalid whisky name"""
        with self.assertRaises(IndexError):
            self.model.recommend("NonexistentWhisky", n_recommendations=3)

    def test_recommend_from_text(self):
        """Test recommendation from text preferences"""
        recs = self.model.recommend_from_preferences("smoky peaty vanilla", n_recommendations=3)
        
        self.assertEqual(len(recs), 3)
        self.assertTrue(all(col in recs.columns for col in ['whisky', 'similarity_score', 'notes']))

    def test_recommend_from_numeric_scores(self):
        """Test recommendation from numeric flavor scores"""
        flavor_scores = {
            'smoky': 220,
            'peaty': 200,
            'vanilla': 180,
        }
        recs = self.model.recommend_from_preferences(flavor_scores, n_recommendations=3)
        
        self.assertEqual(len(recs), 3)
        self.assertTrue(all(col in recs.columns for col in ['whisky', 'similarity_score', 'notes']))

    def test_get_available_flavors(self):
        """Test getting available flavors"""
        flavors = self.model.get_available_flavors()
        
        self.assertIsInstance(flavors, list)
        self.assertGreater(len(flavors), 0)

    def test_similarity_scores_bounded(self):
        """Test that similarity scores are in valid range"""
        recs = self.model.recommend("Macallan 18", n_recommendations=5)
        
        self.assertTrue(all(0 <= score <= 1 for score in recs['similarity_score']))

    def test_n_recommendations_respected(self):
        """Test that requested number of recommendations is returned"""
        for n in [1, 2, 3]:
            recs = self.model.recommend("Macallan 18", n_recommendations=n)
            self.assertEqual(len(recs), n)


class TestCollaborativeFilteringRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Create sample data for all tests"""
        cls.whisky_data = [
            {"name": "Macallan 18", "notes": "rich sherry"},
            {"name": "Lagavulin 16", "notes": "smoky peaty"},
            {"name": "Glenfiddich 12", "notes": "fresh fruity"},
            {"name": "Ardbeg Uigeadail", "notes": "intense peat"},
            {"name": "Glenmorangie 10", "notes": "citrus vanilla"},
        ]
        cls.whisky_df = pd.DataFrame(cls.whisky_data)
        
        np.random.seed(42)
        users = [f"User_{i}" for i in range(1, 11)]
        whisky_names = [w["name"] for w in cls.whisky_data]
        
        ratings_data = []
        for user in users:
            for whisky in whisky_names:
                if np.random.random() > 0.4:
                    rating = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.15, 0.3, 0.3, 0.15])
                    ratings_data.append({"user": user, "whisky": whisky, "rating": rating})
        
        cls.ratings_df = pd.DataFrame(ratings_data)

    def setUp(self):
        """Initialize model for each test"""
        self.model = CollaborativeFilteringRecommender(n_components=3)
        self.model.fit(self.ratings_df)

    def test_model_fit(self):
        """Test that model fits correctly"""
        self.assertIsNotNone(self.model.user_features)
        self.assertIsNotNone(self.model.whisky_features)
        self.assertEqual(self.model.user_features.shape[1], 3)

    def test_predict_rating_valid(self):
        """Test rating prediction for valid user-whisky pair"""
        user = "User_1"
        whisky = "Macallan 18"
        
        rating = self.model.predict_rating(user, whisky)
        
        self.assertIsInstance(rating, (float, np.floating))
        self.assertGreaterEqual(rating, 0)
        self.assertLessEqual(rating, 5)

    def test_predict_rating_invalid_user(self):
        """Test rating prediction with invalid user"""
        with self.assertRaises(KeyError):
            self.model.predict_rating("NonexistentUser", "Macallan 18")

    def test_predict_rating_invalid_whisky(self):
        """Test rating prediction with invalid whisky"""
        with self.assertRaises(KeyError):
            self.model.predict_rating("User_1", "NonexistentWhisky")

    def test_recommend_for_user(self):
        """Test recommendation for a user"""
        user = "User_1"
        recs = self.model.recommend_for_user(user, n_recommendations=3)
        
        self.assertEqual(len(recs), 3)
        self.assertTrue(all(col in recs.columns for col in ['whisky', 'predicted_rating']))

    def test_recommend_excludes_rated(self):
        """Test that recommendations exclude already rated whiskies"""
        user = "User_1"
        recs = self.model.recommend_for_user(user, n_recommendations=10, exclude_rated=True)
        
        rated_whiskies = self.model.user_whisky_matrix.loc[user][
            self.model.user_whisky_matrix.loc[user] > 0
        ].index.tolist()
        
        self.assertFalse(any(w in rated_whiskies for w in recs['whisky']))

    def test_evaluate_returns_metrics(self):
        """Test that evaluation returns proper metrics"""
        test_ratings = self.ratings_df.sample(frac=0.2, random_state=42)
        metrics = self.model.evaluate(test_ratings)
        
        self.assertIsNotNone(metrics)
        self.assertIn('RMSE', metrics)
        self.assertIn('MAE', metrics)
        self.assertIn('MSE', metrics)
        self.assertGreater(metrics['RMSE'], 0)

    def test_n_components_variation(self):
        """Test models with different component numbers"""
        for n_comp in [2, 3, 5]:
            model = CollaborativeFilteringRecommender(n_components=n_comp)
            model.fit(self.ratings_df)
            
            self.assertEqual(model.user_features.shape[1], n_comp)
            self.assertEqual(model.whisky_features.shape[1], n_comp)


class TestHybridRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Create sample data for all tests"""
        cls.whisky_data = [
            {"name": "Macallan 18", "notes": "rich sherry oak vanilla"},
            {"name": "Lagavulin 16", "notes": "smoky peaty iodine sea salt"},
            {"name": "Glenfiddich 12", "notes": "fresh pear apple honey vanilla"},
            {"name": "Ardbeg Uigeadail", "notes": "intense peat smoke bacon"},
            {"name": "Glenmorangie 10", "notes": "citrus vanilla honey oak"},
        ]
        cls.whisky_df = pd.DataFrame(cls.whisky_data)
        
        np.random.seed(42)
        users = [f"User_{i}" for i in range(1, 11)]
        whisky_names = [w["name"] for w in cls.whisky_data]
        
        ratings_data = []
        for user in users:
            for whisky in whisky_names:
                if np.random.random() > 0.4:
                    rating = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.15, 0.3, 0.3, 0.15])
                    ratings_data.append({"user": user, "whisky": whisky, "rating": rating})
        
        cls.ratings_df = pd.DataFrame(ratings_data)

    def setUp(self):
        """Initialize models for each test"""
        self.content_model = ContentBasedRecommender(self.whisky_df)
        self.content_model.fit()
        
        self.collab_model = CollaborativeFilteringRecommender(n_components=3)
        self.collab_model.fit(self.ratings_df)
        
        self.hybrid_model = HybridRecommender(
            self.content_model, 
            self.collab_model, 
            alpha=0.6
        )

    def test_hybrid_initialization(self):
        """Test hybrid model initialization"""
        self.assertIsNotNone(self.hybrid_model.content_model)
        self.assertIsNotNone(self.hybrid_model.collab_model)
        self.assertEqual(self.hybrid_model.alpha, 0.6)

    def test_hybrid_recommendation(self):
        """Test hybrid recommendations"""
        user = "User_1"
        recs = self.hybrid_model.recommend_for_user(user, n_recommendations=3)
        
        self.assertEqual(len(recs), 3)
        self.assertTrue(all(col in recs.columns for col in ['whisky', 'hybrid_score']))

    def test_hybrid_score_bounded(self):
        """Test that hybrid scores are in reasonable range"""
        user = "User_1"
        recs = self.hybrid_model.recommend_for_user(user, n_recommendations=5)
        
        self.assertTrue(all(score >= 0 for score in recs['hybrid_score']))

    def test_different_alpha_values(self):
        """Test hybrid model with different alpha values"""
        for alpha in [0.3, 0.5, 0.8]:
            hybrid = HybridRecommender(self.content_model, self.collab_model, alpha=alpha)
            recs = hybrid.recommend_for_user("User_1", n_recommendations=3)
            
            self.assertEqual(len(recs), 3)
            self.assertTrue(all(col in recs.columns for col in ['whisky', 'hybrid_score']))


class TestTrainingFunctions(unittest.TestCase):
    def setUp(self):
        """Create temporary directory for test outputs"""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_dir = self.temp_dir.name
        
        self.whisky_data = [
            {"name": "Macallan 18", "notes": "rich sherry oak vanilla"},
            {"name": "Lagavulin 16", "notes": "smoky peaty iodine sea salt"},
            {"name": "Glenfiddich 12", "notes": "fresh pear apple honey"},
            {"name": "Ardbeg Uigeadail", "notes": "intense peat smoke bacon"},
            {"name": "Glenmorangie 10", "notes": "citrus vanilla honey oak"},
        ]
        
        np.random.seed(42)
        users = [f"User_{i}" for i in range(1, 6)]
        whisky_names = [w["name"] for w in self.whisky_data]
        
        ratings_data = []
        for user in users:
            for whisky in whisky_names:
                if np.random.random() > 0.3:
                    rating = np.random.choice([1, 2, 3, 4, 5])
                    ratings_data.append({"user": user, "whisky": whisky, "rating": rating})
        
        self.whisky_df = pd.DataFrame(self.whisky_data)
        self.ratings_df = pd.DataFrame(ratings_data)
        
        self.whisky_csv = Path(self.output_dir) / "whiskies.csv"
        self.ratings_csv = Path(self.output_dir) / "ratings.csv"
        
        self.whisky_df.to_csv(self.whisky_csv, index=False)
        self.ratings_df.to_csv(self.ratings_csv, index=False)

    def tearDown(self):
        """Clean up temporary directory"""
        self.temp_dir.cleanup()

    def test_load_data(self):
        """Test loading data from CSV files"""
        whisky_df, ratings_df = load_data(str(self.whisky_csv), str(self.ratings_csv))
        
        self.assertEqual(len(whisky_df), 5)
        self.assertIn('name', whisky_df.columns)
        self.assertIn('notes', whisky_df.columns)
        
        self.assertGreater(len(ratings_df), 0)
        self.assertIn('user', ratings_df.columns)
        self.assertIn('whisky', ratings_df.columns)
        self.assertIn('rating', ratings_df.columns)

    def test_train_models(self):
        """Test training all models"""
        models_dir = Path(self.output_dir) / "models"
        
        content_model, collab_model, hybrid_model = train_models(
            self.whisky_df, 
            self.ratings_df, 
            output_dir=str(models_dir)
        )
        
        self.assertIsNotNone(content_model)
        self.assertIsNotNone(collab_model)
        self.assertIsNotNone(hybrid_model)
        
        self.assertTrue((models_dir / 'content_model.pkl').exists())
        self.assertTrue((models_dir / 'collab_model.pkl').exists())
        self.assertTrue((models_dir / 'hybrid_model.pkl').exists())

    def test_load_models(self):
        """Test loading pre-trained models"""
        models_dir = Path(self.output_dir) / "models"
        
        train_models(
            self.whisky_df, 
            self.ratings_df, 
            output_dir=str(models_dir)
        )
        
        content_model, collab_model, hybrid_model = load_models(str(models_dir))
        
        self.assertIsNotNone(content_model)
        self.assertIsNotNone(collab_model)
        self.assertIsNotNone(hybrid_model)
        
        recs = content_model.recommend("Macallan 18", n_recommendations=2)
        self.assertEqual(len(recs), 2)

    def test_train_and_load_roundtrip(self):
        """Test training models and loading them back"""
        models_dir = Path(self.output_dir) / "models"
        
        train_models(
            self.whisky_df,
            self.ratings_df,
            output_dir=str(models_dir)
        )
        
        content_model, collab_model, hybrid_model = load_models(str(models_dir))
        
        content_recs = content_model.recommend("Macallan 18", n_recommendations=2)
        collab_recs = collab_model.recommend_for_user("User_1", n_recommendations=2)
        hybrid_recs = hybrid_model.recommend_for_user("User_1", n_recommendations=2)
        
        self.assertEqual(len(content_recs), 2)
        self.assertEqual(len(collab_recs), 2)
        self.assertEqual(len(hybrid_recs), 2)


if __name__ == '__main__':
    unittest.main()
