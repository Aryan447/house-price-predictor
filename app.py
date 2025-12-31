"""
Flask API for house price prediction.
"""

from flask import Flask, request, jsonify, render_template_string
import pickle
import numpy as np
import os
from datetime import datetime

app = Flask(__name__)

MODEL_PATH = os.getenv('MODEL_PATH', 'model.pkl')

try:
    with open(MODEL_PATH, 'rb') as f:
        model_data = pickle.load(f)
        model = model_data['model']
        scaler = model_data['scaler']
    print("✓ Model loaded successfully!")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    model = None
    scaler = None

HOME_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>House Price Predictor API</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 900px;
            margin: 50px auto;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }
        .container {
            background: white;
            padding: 40px;
            border-radius: 15px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
        }
        h1 {
            color: #667eea;
            text-align: center;
        }
        .status {
            background: #4CAF50;
            color: white;
            padding: 15px;
            border-radius: 8px;
            text-align: center;
            margin: 20px 0;
        }
        .endpoint {
            background: #f5f5f5;
            padding: 20px;
            border-radius: 8px;
            margin: 15px 0;
        }
        pre {
            background: #282c34;
            color: #abb2bf;
            padding: 15px;
            border-radius: 5px;
            overflow-x: auto;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🏠 House Price Predictor API</h1>
        <div class="status">✓ API is running</div>

        <h2>Endpoints</h2>

        <div class="endpoint">
            <h3>GET /health</h3>
            <p>Health check endpoint</p>
        </div>

        <div class="endpoint">
            <h3>POST /predict</h3>
            <p>Make a prediction</p>
            <p><strong>Request:</strong></p>
            <pre>{
  "features": [8.3252, 41.0, 6.98, 1.02, 322.0, 2.55, 37.88, -122.23]
}</pre>
            <p><strong>Example with cURL:</strong></p>
            <pre>curl -X POST http://localhost:5000/predict \\
  -H "Content-Type: application/json" \\
  -d '{"features": [8.3252, 41.0, 6.98, 1.02, 322.0, 2.55, 37.88, -122.23]}'</pre>
        </div>
    </div>
</body>
</html>
"""

@app.route('/', methods=['GET'])
def home():
    return render_template_string(HOME_PAGE)

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    }), 200

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return jsonify({
            'error': 'Model not loaded',
            'status': 'error'
        }), 500

    try:
        data = request.get_json()

        if not data or 'features' not in data:
            return jsonify({
                'error': 'Missing "features" in request body',
                'status': 'error'
            }), 400

        features = data['features']

        if len(features) != 8:
            return jsonify({
                'error': f'Expected 8 features, got {len(features)}',
                'status': 'error'
            }), 400

        features_array = np.array(features).reshape(1, -1)
        features_scaled = scaler.transform(features_array)
        prediction = model.predict(features_scaled)[0]

        prediction_formatted = f"${prediction * 100000:,.0f}"

        return jsonify({
            'prediction': round(float(prediction), 3),
            'prediction_formatted': prediction_formatted,
            'status': 'success',
            'timestamp': datetime.now().isoformat()
        }), 200

    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 500

if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
