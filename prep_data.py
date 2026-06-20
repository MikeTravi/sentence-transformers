import pandas as pd
import numpy as np

# 1. Load your original scotch file from your computer
df_scotch = pd.read_csv('scotch_flavors.csv')

# 2. Build a new structure matching your BigQuery table columns exactly
df_ready = pd.DataFrame()
df_ready['name'] = df_scotch['name']
df_ready['category'] = df_scotch['category']
df_ready['brand'] = np.nan  # Injects an empty column for brand
df_ready['rating'] = df_scotch['review_points'].astype(float)  # Matches your FLOAT64 'rating' column
df_ready['price'] = df_scotch['price'].astype(str)
df_ready['currency'] = df_scotch['currency']
df_ready['description'] = df_scotch['description']
df_ready['flavors'] = df_scotch['flavors']

# 3. Save it out as a brand new clean CSV file on your computer
df_ready.to_csv('scotch_ready.csv', index=False)
print("Success! 'scotch_ready.csv' has been created on your machine.")