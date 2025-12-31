"""
Unit tests for the Flask API.
"""

import pytest
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import app

@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

def test_home_page(client):
    response = client.get('/')
    assert response.status_code == 200

def test_health_check(client):
    response = client.get('/health')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['status'] == 'healthy'

def test_predict_valid_input(client):
    payload = {
        'features': [8.3252, 41.0, 6.98, 1.02, 322.0, 2.55, 37.88, -122.23]
    }
    response = client.post('/predict',
                          data=json.dumps(payload),
                          content_type='application/json')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['status'] == 'success'
    assert 'prediction' in data

def test_predict_missing_features(client):
    payload = {'data': [1, 2, 3]}
    response = client.post('/predict',
                          data=json.dumps(payload),
                          content_type='application/json')
    assert response.status_code == 400

def test_predict_wrong_feature_count(client):
    payload = {'features': [1, 2, 3]}
    response = client.post('/predict',
                          data=json.dumps(payload),
                          content_type='application/json')
    assert response.status_code == 400

if __name__ == '__main__':
    pytest.main([__file__, '-v'])
