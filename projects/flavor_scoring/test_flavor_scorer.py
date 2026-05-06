import os
import unittest

import numpy as np
import pandas as pd

from flavor_scorer import DEFAULT_WEIGHTS_MATRIX, FlavorScorer

DATA_DIR = os.path.dirname(os.path.abspath(__file__))


class MyTestCase(unittest.TestCase):

    def setUp(self):
        self.scorer = FlavorScorer()
        self.tasting_note_df = pd.read_csv(os.path.join(DATA_DIR, "tasting_notes.csv"))
        self.flavor_df = pd.read_csv(os.path.join(DATA_DIR, "flavor.csv")).iloc[:, 1:8]
        self.flavor_lookup = self.scorer._build_flavor_lookup(self.flavor_df)
        self.attributes = ["nose", "palate", "finish "]

    def test_parse_observations(self):
        tasting_note_id = self.tasting_note_df.iloc[1]

        nose_expected = {0: "Oak", 1: "Cigar Box"}
        palate_expected = {0: "Oranges", 1: "Roasted"}
        finish_expected = {0: "Wood", 1: "Thyme"}
        self.assertEqual(nose_expected, self.scorer._parse_observations(tasting_note_id, "nose"))
        self.assertEqual(
            palate_expected, self.scorer._parse_observations(tasting_note_id, "palate")
        )
        self.assertEqual(
            finish_expected, self.scorer._parse_observations(tasting_note_id, "finish ")
        )

    def test_parse_observations2(self):
        tasting_note_id = self.tasting_note_df.iloc[0]

        nose_expected = {0: "Apple", 1: "Cinnamon", 2: "Vanilla", 3: "Raspberry"}
        palate_expected = {0: "Basil"}
        finish_expected = {0: "Mint", 1: "Sage"}
        self.assertEqual(nose_expected, self.scorer._parse_observations(tasting_note_id, "nose"))
        self.assertEqual(
            palate_expected, self.scorer._parse_observations(tasting_note_id, "palate")
        )
        self.assertEqual(
            finish_expected, self.scorer._parse_observations(tasting_note_id, "finish ")
        )

    def test_parse_observations4(self):
        record = self.tasting_note_df.iloc[2]
        expected_output = {0: "Cooked maize"}

        actual_result = self.scorer._parse_observations(record, "nose")
        self.assertEqual(actual_result, expected_output)

    def test_parse_observations5(self):
        record = {"nose": ""}
        result = self.scorer._parse_observations(record, "nose")
        self.assertEqual(result, {0: ""})

    def test_calculate_bos(self):
        obs = {0: "Vanilla", 1: "Coffee", 2: "Cream"}
        result = self.scorer._calculate_bos(obs, self.flavor_lookup, DEFAULT_WEIGHTS_MATRIX)
        expected = np.array([112, 3, 0, 47.25, 14.5, 55.25])
        np.testing.assert_array_equal(expected, result)

    def test_calculate_bos2(self):
        obs = {0: "Vanilla", 1: "Toasted Oak", 2: "Socks"}
        result = self.scorer._calculate_bos(obs, self.flavor_lookup, DEFAULT_WEIGHTS_MATRIX)
        expected = np.array([81, 0, 0, 2.25, 0, 2.25])
        np.testing.assert_array_equal(result, expected)

    def test_calculate_tasting_note(self):
        tasting_note = self.tasting_note_df.iloc[1]
        # "Oranges" and "Roasted" are absent from the flavor table; only Oak, Cigar Box, Wood, Thyme match
        expected = np.array([0.0, 0.0, 0.0, 32.4, 7.2, 0.0])
        result = self.scorer.calculate_tasting_score(tasting_note, self.flavor_df)
        np.testing.assert_allclose(result, expected)


if __name__ == "__main__":
    unittest.main()
