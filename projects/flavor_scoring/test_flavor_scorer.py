import unittest
import pandas as pd
import numpy as np
from flavor_scorer import FlavorScorer, DEFAULT_WEIGHTS_MATRIX


class MyTestCase(unittest.TestCase):

    def setUp(self):
        """Set up test fixtures before each test method."""
        self.scorer = FlavorScorer()
        self.tasting_note_df = pd.read_csv('tasting_notes.csv')
        self.flavor_df = pd.read_csv("flavor.csv").iloc[:, 1:8]
        self.flavor_lookup = self.scorer._build_flavor_lookup(self.flavor_df)
        self.attributes = ["nose", "palate", "finish "]
        DEFAULT_WEIGHTS_MATRIX = [
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0.60, 0.40, 0, 0, 0, 0, 0, 0, 0, 0],
            [0.45, 0.30, 0.25, 0, 0, 0, 0, 0, 0, 0],
            [0.35, 0.30, 0.20, 0.15, 0, 0, 0, 0, 0, 0],
            [0.30, 0.25, 0.20, 0.15, 0.10, 0, 0, 0, 0, 0],
            [0.25, 0.22, 0.20, 0.15, 0.10, 0.08, 0, 0, 0, 0],
            [0.23, 0.20, 0.17, 0.13, 0.11, 0.09, 0.07, 0, 0, 0],
            [0.22, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05, 0, 0],
            [0.20, 0.17, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05, 0.03, 0],
            [0.19, 0.17, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05, 0.03, 0.01]
        ]

    def test_parse_observations(self):
        df = pd.read_csv('tasting_notes.csv')
        tasting_note_id = df.iloc[1]

        nose_expected = {0: 'Oak', 1: 'Cigar Box'}
        palate_expected = {0: 'Oranges', 1: 'Roasted'}
        finish_expected = {0: 'Wood', 1: 'Thyme'}
        self.assertEqual(nose_expected, self.scorer._parse_observations(tasting_note_id, "nose"))
        self.assertEqual(palate_expected, self.scorer._parse_observations(tasting_note_id, "palate"))
        self.assertEqual(finish_expected, self.scorer._parse_observations(tasting_note_id, "finish "))

    def test_parse_observations2(self):
        df = pd.read_csv('tasting_notes.csv')
        tasting_note_id = df.iloc[0]

        nose_expected = {0: 'Apple', 1: 'Cinnamon', 2: 'Vanilla', 3: 'Raspberry'}
        palate_expected = {0: 'Basil'}
        finish_expected = {0: 'Mint', 1: 'Sage'}
        self.assertEqual(nose_expected, self.scorer._parse_observations(tasting_note_id, "nose"))
        self.assertEqual(palate_expected, self.scorer._parse_observations(tasting_note_id, "palate"))
        self.assertEqual(finish_expected, self.scorer._parse_observations(tasting_note_id, "finish "))

    def test_parse_observations4(self):
        record = self.tasting_note_df.iloc[2]
        expected_output = {0: 'Cooked maize'}

        actual_result = self.scorer._parse_observations(record, "nose")
        self.assertEqual(actual_result, expected_output)

    def test_parse_observations5(self):
        record = {"nose": ""}
        result = self.scorer._parse_observations(record, "nose")
        self.assertEqual(result, {0: ''})

    def test_calculate_bos(self):
        obs = {0: 'Vanilla', 1: 'Coffee', 2: 'Cream'}
        result = self.scorer._calculate_bos(obs, self.flavor_lookup, DEFAULT_WEIGHTS_MATRIX)
        expected = np.array([112, 3, 0, 47.25, 14.5, 55.25])
        np.testing.assert_array_equal(expected, result)

    def test_calculate_bos2(self):
        #Test for observations not in flavor table
        #------REVIEW THIS WITH ANDY-------------
        obs = {0: 'Vanilla', 1: "Toasted Oak", 2: "Socks"}
        result = self.scorer._calculate_bos(obs, self.flavor_lookup, DEFAULT_WEIGHTS_MATRIX)

        expected = np.array([81, 0, 0, 2.25, 0, 2.25])
        np.testing.assert_array_equal(result, expected)

    def test_calculate_tasting_note(self):
        df = pd.read_csv('tasting_notes.csv')
        tasting_note = df.iloc[1]
        expected = np.array([38.4, 14.4, 0, 47.6, 16.8, 0])
        result = self.scorer.calculate_tasting_score(tasting_note, self.flavor_df)
        np.testing.assert_allclose(result, expected)



if __name__ == '__main__':
    unittest.main()
