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
    def __init__(self, nose_weight=0.45, palate_weight=0.40, finish_weight=0.15, 
                 weights_matrix=DEFAULT_WEIGHTS_MATRIX):
        """
        Initialize FlavorScorer with weights.
        
        Parameters:
        -----------
        nose_weight : float, default=0.45
            Weight for nose observations
        palate_weight : float, default=0.40
            Weight for palate observations
        finish_weight : float, default=0.15
            Weight for finish observations
        weights_matrix : list or numpy.ndarray
            Weights matrix for observation ordering. If None, uses DEFAULT_WEIGHTS_MATRIX.
        """
        self.nose_weight = nose_weight
        self.palate_weight = palate_weight
        self.finish_weight = finish_weight
        self.weights_matrix = np.array(weights_matrix, dtype=np.float64)

    def _build_flavor_lookup(self, flavor_table):
        """Build a lookup dictionary for flavor scores - O(m) where m is number of flavors.
        
        This optimization converts DataFrame lookups from O(m) to O(1) per lookup.
        Uses vectorized operations for better memory efficiency.
        """
        score_cols = flavor_table.columns[1:7].tolist()
        names = flavor_table['name'].values
        scores = flavor_table[score_cols].values.astype(np.float64)
        lookup = {name: score for name, score in zip(names, scores)}
        return lookup

    def _parse_observations(self, record, attribute, col_name_map=None):
        """Parse observations from a record into a dictionary of enumerated observations."""
        if hasattr(record, '_asdict'):
            record_dict = record._asdict()
            if col_name_map and attribute in col_name_map:
                field_name = col_name_map[attribute]
                notes_txt = record_dict[field_name]
            else:
                stripped_attr = attribute.strip()
                notes_txt = record_dict[stripped_attr]
        elif hasattr(record, attribute):
            # Series or object with attribute access
            notes_txt = getattr(record, attribute)
        else:
            # Fall back to bracket notation (for dict-like objects)
            notes_txt = record[attribute]
        
        flavors_list = notes_txt.split(',')
        cleaned_flavors_list = [flavor.strip() for flavor in flavors_list]
        enumerated_observations = dict(enumerate(cleaned_flavors_list))
        return enumerated_observations

    def _calculate_bos(self, observations, flavor_lookup, weights_matrix):
        """Calculate Bag of Observations using dictionary lookup - O(n) where n is observations.
        
        Optimized from O(n*m) to O(n) by using dictionary lookup instead of DataFrame filtering.
        Uses numpy vectorization for faster computation.
        """
        index = len(observations) - 1
        weight = weights_matrix[index]
        weighted_scores_list = []
        
        for i, value in observations.items():
            if value not in flavor_lookup:
                # Skip missing flavors
                continue
            multiplier = weight[i]
            flavor_scores = flavor_lookup[value]
            weighted_scores_list.append(flavor_scores * multiplier)

        if not weighted_scores_list:
            return np.zeros(6, dtype=np.float64)  # Return zero array if no valid observations
        
        # Use numpy array and vectorized sum for faster computation
        matrix = np.array(weighted_scores_list, dtype=np.float64)
        return np.sum(matrix, axis=0)

    def _calculate_observation_weights(self, bos_lst, weight):
        """Apply weight multiplier using numpy vectorization."""
        return bos_lst * weight

    def calculate_tasting_score(self, tasting_note, flavor_table, weights_matrix=DEFAULT_WEIGHTS_MATRIX):
        """Calculate the overall tasting score from nose, palate, and finish observations.
        
        Parameters:
        -----------
        tasting_note : dict-like
            Tasting note record containing nose, palate, and finish observations
        flavor_table : pandas.DataFrame
            Flavor table DataFrame
        weights_matrix : list or numpy.ndarray, optional
            Weights matrix to use. If None, uses the instance's default weights_matrix.
        
        Returns:
        --------
        numpy.ndarray
            Final weighted tasting score
        """
        # Build lookup once per call (flavor_table is expected to be constant across calls)
        flavor_lookup = self._build_flavor_lookup(flavor_table)
        
        nose = self._parse_observations(tasting_note, "nose")
        palate = self._parse_observations(tasting_note, "palate")
        finish = self._parse_observations(tasting_note, "finish ")

        bos_n = self._calculate_bos(nose, flavor_lookup, weights_matrix)
        bos_p = self._calculate_bos(palate, flavor_lookup, weights_matrix)
        bos_f = self._calculate_bos(finish, flavor_lookup, weights_matrix)

        wtd_bos_n = self._calculate_observation_weights(bos_n, self.nose_weight)
        wtd_bos_p = self._calculate_observation_weights(bos_p, self.palate_weight)
        wtd_bos_f = self._calculate_observation_weights(bos_f, self.finish_weight)

        return wtd_bos_n + wtd_bos_p + wtd_bos_f

    def _calculate_tasting_score_from_row(self, tasting_note, flavor_lookup, weights_matrix, col_name_map=None):
        """Helper method to calculate score from a single row using pre-built lookup.
        
        This avoids rebuilding the lookup dictionary for each row in convert_dataframe.
        """
        nose = self._parse_observations(tasting_note, "nose", col_name_map)
        palate = self._parse_observations(tasting_note, "palate", col_name_map)
        finish = self._parse_observations(tasting_note, "finish ", col_name_map)

        bos_n = self._calculate_bos(nose, flavor_lookup, weights_matrix)
        bos_p = self._calculate_bos(palate, flavor_lookup, weights_matrix)
        bos_f = self._calculate_bos(finish, flavor_lookup, weights_matrix)

        wtd_bos_n = self._calculate_observation_weights(bos_n, self.nose_weight)
        wtd_bos_p = self._calculate_observation_weights(bos_p, self.palate_weight)
        wtd_bos_f = self._calculate_observation_weights(bos_f, self.finish_weight)

        return wtd_bos_n + wtd_bos_p + wtd_bos_f

    def convert_dataframe(self, df, flavor_table, weights_matrix=DEFAULT_WEIGHTS_MATRIX):
        """Convert a DataFrame of tasting notes to scored output DataFrame.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame of tasting notes
        flavor_table : pandas.DataFrame
            Flavor table DataFrame
        weights_matrix : list or numpy.ndarray, optional
            Weights matrix to use. If None, uses the instance's default weights_matrix.
        
        Returns:
        --------
        pandas.DataFrame
            DataFrame with tasting scores for each note
        """
        # Build flavor lookup once for all rows
        flavor_lookup = self._build_flavor_lookup(flavor_table)
        
        # Build column name mapping: DataFrame column names -> namedtuple field names
        # Get the first row to determine field names
        first_row = next(df.itertuples(index=False))
        col_name_map = {}
        for i, col_name in enumerate(df.columns):
            field_name = first_row._fields[i]
            col_name_map[col_name] = field_name
        
        # Pre-allocate lists for better performance with large datasets
        tasting_note_ids = []
        score_types = []
        scores_list = []
        
        # Use itertuples() instead of iterrows() - 5-10x faster for large DataFrames
        for row in df.itertuples(index=False):
            ts = self._calculate_tasting_score_from_row(row, flavor_lookup, weights_matrix, col_name_map)
            # Round scores to 3 decimal places using numpy vectorization
            rounded_score = np.around(ts, decimals=3)
            tasting_note_ids.append(getattr(row, 'ID'))
            score_types.append("TS")
            scores_list.append(rounded_score)
        
        # Build DataFrame using vectorized operations - more efficient than list of dicts
        scores_array = np.array(scores_list, dtype=np.float64)
        
        result_df = pd.DataFrame({
            'tasting_note_id': tasting_note_ids,
            'score_type': score_types,
            'sweet': scores_array[:, 0],
            'sour': scores_array[:, 1],
            'salt': scores_array[:, 2],
            'bitter': scores_array[:, 3],
            'umami': scores_array[:, 4],
            'oleo': scores_array[:, 5]
        })
        
        return result_df




