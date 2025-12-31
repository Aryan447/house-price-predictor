# 🏠 House Price Predictor

End-to-end ML model with Linear Regression, Flask API, Docker, and CI/CD.

## Quick Start

### Local Development
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
python app.py
```

### Docker
```bash
docker build -t house-price-predictor .
docker run -d -p 5000:5000 house-price-predictor
```

## API Endpoints

- `GET /` - Home page with documentation
- `GET /health` - Health check
- `POST /predict` - Make predictions

## Testing
```bash
pytest test_app.py -v
```
