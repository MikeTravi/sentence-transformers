# Firetail

A microservices-based platform for whiskey recommendation and flavor analysis.

## Overview

Firetail consists of two main services:

- **Nova**: A whiskey recommendation engine that suggests whiskeys based on user preferences
- **Flavor Scoring**: A machine learning service that analyzes and scores whiskey flavor profiles

## Project Structure

```
firetail/
├── projects/
│   ├── flavor_scoring/      # Flavor analysis ML service
│   │   ├── flavor_scorer.py
│   │   ├── main.py
│   │   ├── calculate.ipynb
│   │   ├── test_flavor_scorer.py
│   │   └── data/
│   └── nova/                # Whiskey recommendation service
│       ├── recommender.py
│       ├── main.py
│       ├── test_recommender.py
│       └── whiskey_recommender_demo.ipynb
├── k8s/                     # Kubernetes configurations
│   ├── flavor_scoring/
│   │   ├── deployment.yaml
│   │   └── service.yaml
│   └── nova/
│       ├── deployment.yaml
│       └── service.yaml
└── docker-compose.yml       # Local development setup
```

## Getting Started

### Prerequisites

- Python 3.x
- Docker & Docker Compose (for containerized setup)
- Kubernetes (for deployment)

### Local Development

1. **Install dependencies:**
   ```bash
   pip install -r requirements-dev.txt
   ```

2. **Run individual services:**

   **Flavor Scoring:**
   ```bash
   cd projects/flavor_scoring
   pip install -r requirements.txt
   python main.py
   ```

   **Nova (Whiskey Recommender):**
   ```bash
   cd projects/nova
   pip install -r requirements.txt
   python main.py
   ```

3. **Using Docker Compose:**
   ```bash
   docker-compose up
   ```

## Services

### Flavor Scoring
Machine learning service for analyzing whiskey flavor profiles and generating flavor scores.

- **Location**: `projects/flavor_scoring/`
- **Main Entry**: `main.py`
- **Tests**: `test_flavor_scorer.py`
- **Data Files**: Sample data in `data/` directory

### Nova (Whiskey Recommender)
Recommendation engine that suggests whiskeys based on user preferences and flavor profiles.

- **Location**: `projects/nova/`
- **Main Entry**: `main.py`
- **Tests**: `test_recommender.py`
- **Demo**: See `whiskey_recommender_demo.ipynb` for usage examples

## Deployment

### Kubernetes

Deploy both services to a Kubernetes cluster:

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/serviceaccount.yaml
kubectl apply -f k8s/flavor_scoring/
kubectl apply -f k8s/nova/
```

### Docker

Each service has its own `Dockerfile` for containerization.

## Testing

Run tests for each service:

```bash
# Flavor Scoring tests
python projects/flavor_scoring/test_flavor_scorer.py

# Nova tests
python projects/nova/test_recommender.py
```

## Development

- See `pyproject.toml` for project configuration
- Use `requirements-dev.txt` for development dependencies
- Build system uses BUCK (see `BUCK` files)

## License

[Add your license information here]
