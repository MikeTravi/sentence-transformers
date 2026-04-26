# Whisky Recommender System

A machine learning recommender system for whiskies based on user tasting notes. This project uses Jupyter notebooks to implement and compare different recommendation algorithms.

## Features

- **Content-Based Filtering**: Uses TF-IDF vectorization to find similar whiskies based on tasting notes
- **Collaborative Filtering**: Uses Non-negative Matrix Factorization (NMF) to learn user preferences from ratings
- **Hybrid Recommender**: Combines both approaches for improved recommendations
- **Visualization**: Comprehensive graphs and charts to analyze model performance and recommendations

## Setup

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Launch Jupyter Notebook:
```bash
jupyter notebook
```

3. Open `whisky_recommender.ipynb` and run the cells sequentially.

## Usage

The notebook includes sample data for demonstration. To use your own data:

1. Replace the sample whisky data in Section 2 with your own dataset
2. Ensure your data has columns for whisky names and tasting notes
3. Provide user ratings data with columns: user, whisky, rating

## Models

### Content-Based Filtering
- Uses TF-IDF to vectorize tasting notes
- Computes cosine similarity between whiskies
- Recommends whiskies with similar flavor profiles

### Collaborative Filtering
- Uses NMF matrix factorization
- Learns latent user preferences and whisky characteristics
- Predicts ratings for unrated whiskies

### Hybrid Recommender
- Combines content-based and collaborative filtering
- Adjustable weight (alpha parameter) to balance the two approaches

## Visualization

The notebook includes various visualizations:
- Rating distribution and statistics
- Whisky similarity heatmaps
- Model performance comparisons
- Hyperparameter tuning analysis
- Tasting notes frequency analysis

## Next Steps

- Load your own whisky dataset
- Tune hyperparameters (alpha in hybrid, n_components in NMF)
- Add more sophisticated text processing
- Implement additional models (e.g., deep learning-based recommendations)
- Add evaluation metrics like precision@k, recall@k

