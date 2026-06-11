import click
from pathlib import Path
from ml_models.train import train_models, load_data


@click.group()
def main():
    """Firetail ML Training CLI"""
    pass


@main.command()
@click.option('--whiskies', default='whiskies.csv', help='Path to whiskies CSV file')
@click.option('--ratings', default='ratings.csv', help='Path to ratings CSV file')
@click.option('--output', default='models', help='Output directory for trained models')
def train(whiskies, ratings, output):
    """Train ML models from CSV data"""
    click.echo(f"Loading data from {whiskies} and {ratings}...")
    whisky_df, ratings_df = load_data(whiskies, ratings)
    
    click.echo(f"Loaded {len(whisky_df)} whiskies and {len(ratings_df)} ratings")
    click.echo("Training models...")
    
    train_models(whisky_df, ratings_df, output_dir=output)
    click.echo(f"✓ All models trained and saved to {output}/")


if __name__ == '__main__':
    main()
