import numpy as np
import pandas as pd


# Default weights matrix for observation weighting
DEFAULT_WEIGHTS_MATRIX = [
    [1,   0,   0,   0,   0,   0,   0,   0,   0,   0],
    [0.60,  0.40,   0,   0,   0,   0,   0,   0,   0,   0],
    [0.45,  0.30,  0.25,   0,   0,   0,   0,   0,   0,   0],
    [0.35,  0.30,  0.20,  0.15,   0,   0,   0,   0,   0,   0],
    [0.30,  0.25,  0.20,  0.15,  0.10,   0,   0,   0,   0,   0],
    [0.25,  0.22,  0.20,  0.15,  0.10,  0.08,   0,   0,   0,   0],
    [0.23,  0.20,  0.17,  0.13,  0.11,  0.09,  0.07,   0,   0,   0],
    [0.22,  0.18,  0.15,  0.13,  0.11,  0.09,  0.07,  0.05,   0,   0],
    [0.20,  0.17,  0.15,  0.13,  0.11,  0.09,  0.07,  0.05,  0.03,   0],
    [0.19,  0.17,  0.15,  0.13,  0.11,  0.09,  0.07,  0.05,  0.03,  0.01]
]


class FlavorScorer:
    """Scorer for flavor profiles based on tasting notes."""

    def __init__(
        self,
        nose_weight=0.45,
        palate_weight=0.40,
        finish_weight=0.15,
        weights_matrix=DEFAULT_WEIGHTS_MATRIX,
    ):
        """Initialize FlavorScorer with observation weights.
        
        Args:
            nose_weight: Weight for nose observations
            palate_weight: Weight for palate observations
            finish_weight: Weight for finish observations
            weights_matrix: Weights matrix for observation ordering
        """
        self.nose_weight = nose_weight
        self.palate_weight = palate_weight
        self.finish_weight = finish_weight
        self.weights_matrix = np.array(weights_matrix, dtype=np.float64)

    def _build_flavor_lookup(self, flavor_table: pd.DataFrame) -> dict:
        """Build a lookup dictionary for fast flavor score access.
        
        Converts DataFrame lookups from O(m) to O(1) per lookup.
        """
        names = flavor_table['name'].values
        scores = flavor_table.iloc[:, 1:7].values.astype(np.float64)
        return {name: score for name, score in zip(names, scores)}

    def _parse_observations(self, record, attribute: str) -> dict:
        """Parse comma-separated observations from a record.
        
        Args:
            record: Record containing tasting observations
            attribute: Field name to parse (nose, palate, finish)
        
        Returns:
            Dictionary mapping index to flavor observation
        """
        # Handle different record types (dict, Series, namedtuple)
        if isinstance(record, dict):
            notes_txt = record[attribute]
        elif hasattr(record, attribute):
            notes_txt = getattr(record, attribute)
        else:
            notes_txt = record[attribute.strip()]
        
        flavors = [f.strip() for f in notes_txt.split(',')]
        return dict(enumerate(flavors))

    def _calculate_bos(
        self, observations: dict, flavor_lookup: dict, weights_matrix: np.ndarray
    ) -> np.ndarray:
        """Calculate Bag of Observations using vectorized operations.
        
        Args:
            observations: Enumerated flavor observations
            flavor_lookup: Lookup table for flavor scores
            weights_matrix: Weights matrix for scoring
        
        Returns:
            Weighted sum of flavor scores
        """
        if not observations:
            return np.zeros(6, dtype=np.float64)
        
        index = min(len(observations) - 1, len(weights_matrix) - 1)
        weight = weights_matrix[index]
        
        weighted_scores = []
        for i, flavor in observations.items():
            if flavor in flavor_lookup and i < len(weight):
                weighted_scores.append(flavor_lookup[flavor] * weight[i])
        
        return np.sum(weighted_scores, axis=0) if weighted_scores else np.zeros(6, dtype=np.float64)

    def _score_observations(
        self, observations: dict, flavor_lookup: dict, weights_matrix: np.ndarray, obs_weight: float
    ) -> np.ndarray:
        """Calculate weighted score for observations.
        
        Args:
            observations: Enumerated flavor observations
            flavor_lookup: Lookup table for flavor scores
            weights_matrix: Weights matrix for scoring
            obs_weight: Weight multiplier for this observation type
        
        Returns:
            Weighted observation scores
        """
        bos = self._calculate_bos(observations, flavor_lookup, weights_matrix)
        return bos * obs_weight

    def calculate_tasting_score(self, tasting_note, flavor_table, weights_matrix=DEFAULT_WEIGHTS_MATRIX):
        """Calculate overall tasting score from tasting observations.
        
        Args:
            tasting_note: Record with nose, palate, finish observations
            flavor_table: DataFrame with flavor score reference table
            weights_matrix: Optional custom weights matrix
        
        Returns:
            numpy array of 6 flavor scores
        """
        flavor_lookup = self._build_flavor_lookup(flavor_table)
        
        nose = self._parse_observations(tasting_note, "nose")
        palate = self._parse_observations(tasting_note, "palate")
        finish = self._parse_observations(tasting_note, "finish ")
        
        nose_score = self._score_observations(nose, flavor_lookup, weights_matrix, self.nose_weight)
        palate_score = self._score_observations(palate, flavor_lookup, weights_matrix, self.palate_weight)
        finish_score = self._score_observations(finish, flavor_lookup, weights_matrix, self.finish_weight)
        
        return nose_score + palate_score + finish_score

    def calculate_tasting_score_from_dict(self, tasting_note: dict, flavor_table):
        """Calculate tasting score from a dictionary (simplified API)."""
        return self.calculate_tasting_score(tasting_note, flavor_table)

    def _calculate_tasting_score_from_row(
        self, tasting_note, flavor_lookup: dict, weights_matrix: np.ndarray, col_name_map=None
    ) -> np.ndarray:
        """Calculate score from a single DataFrame row using pre-built lookup."""
        nose = self._parse_observations(tasting_note, "nose")
        palate = self._parse_observations(tasting_note, "palate")
        finish = self._parse_observations(tasting_note, "finish ")
        
        nose_score = self._score_observations(nose, flavor_lookup, weights_matrix, self.nose_weight)
        palate_score = self._score_observations(palate, flavor_lookup, weights_matrix, self.palate_weight)
        finish_score = self._score_observations(finish, flavor_lookup, weights_matrix, self.finish_weight)
        
        return nose_score + palate_score + finish_score

    def convert_dataframe(self, df: pd.DataFrame, flavor_table: pd.DataFrame, weights_matrix=DEFAULT_WEIGHTS_MATRIX) -> pd.DataFrame:
        """Convert DataFrame of tasting notes to scored output.
        
        Args:
            df: DataFrame of tasting notes
            flavor_table: Flavor score reference table
            weights_matrix: Optional custom weights matrix
        
        Returns:
            DataFrame with tasting scores for each note
        """
        flavor_lookup = self._build_flavor_lookup(flavor_table)
        
        # Pre-allocate lists for performance
        tasting_note_ids = []
        scores_list = []
        
        # Use itertuples() for 5-10x faster iteration than iterrows()
        for row in df.itertuples(index=False):
            ts = self._calculate_tasting_score_from_row(row, flavor_lookup, weights_matrix)
            tasting_note_ids.append(getattr(row, 'ID'))
            scores_list.append(np.around(ts, decimals=3))
        
        # Build result DataFrame using vectorized operations
        scores_array = np.array(scores_list, dtype=np.float64)
        
        return pd.DataFrame({
            'tasting_note_id': tasting_note_ids,
            'score_type': ['TS'] * len(tasting_note_ids),
            'sweet': scores_array[:, 0],
            'sour': scores_array[:, 1],
            'salt': scores_array[:, 2],
            'bitter': scores_array[:, 3],
            'umami': scores_array[:, 4],
            'oleo': scores_array[:, 5]
        })




