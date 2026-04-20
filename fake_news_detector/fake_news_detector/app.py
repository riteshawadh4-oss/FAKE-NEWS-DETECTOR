"""
Fake News Detection - Flask Web Application
ANN-powered end-to-end fake news detection system
"""

import os
import re
import pickle
import numpy as np
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import json

app = Flask(__name__)
CORS(app)

# Load model
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model', 'ann_model.pkl')
META_PATH  = os.path.join(os.path.dirname(__file__), 'model', 'metadata.pkl')

model    = None
metadata = {}

def load_model():
    global model, metadata
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    if os.path.exists(META_PATH):
        with open(META_PATH, 'rb') as f:
            metadata = pickle.load(f)
    print("✅ Model loaded successfully")

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def analyze_text(text):
    clean = preprocess(text)
    proba = model.predict_proba([clean])[0]
    pred  = model.predict([clean])[0]

    fake_prob = float(proba[1])
    real_prob = float(proba[0])
    
    # Confidence level label
    conf = max(fake_prob, real_prob)
    if conf >= 0.85:
        confidence_label = "Very High"
    elif conf >= 0.70:
        confidence_label = "High"
    elif conf >= 0.55:
        confidence_label = "Moderate"
    else:
        confidence_label = "Low"

    # Linguistic signals
    signals = detect_signals(text)
    
    return {
        'prediction': 'FAKE' if pred == 1 else 'REAL',
        'fake_probability': round(fake_prob * 100, 1),
        'real_probability': round(real_prob * 100, 1),
        'confidence': round(conf * 100, 1),
        'confidence_label': confidence_label,
        'signals': signals,
        'word_count': len(text.split()),
    }

def detect_signals(text):
    """Heuristic linguistic signal detection for explainability."""
    text_lower = text.lower()
    signals = []

    SENSATIONAL = ['shocking', 'bombshell', 'exposed', 'must share', 'urgent',
                   'breaking', 'secret', 'hidden', 'suppressed', 'banned',
                   'they dont want', 'wake up', 'sheeple', 'truth revealed']
    CONSPIRACY   = ['deep state', 'new world order', 'globalist', 'illuminati',
                    'reptilian', 'chemtrail', 'microchip', 'mind control',
                    'big pharma', 'whistleblower', 'leaked', 'cover-up']
    CREDIBLE     = ['according to', 'study shows', 'researchers', 'published',
                    'official', 'government', 'data shows', 'percent', 'report']
    EMOTIONAL    = ['outrage', 'disgusting', 'unbelievable', 'insane', 'crazy',
                    'unbelievable', 'terrifying', 'you wont believe']

    for word in SENSATIONAL:
        if word in text_lower:
            signals.append({'type': 'warning', 'icon': '⚠️', 'text': f'Sensational language: "{word}"'})
    for word in CONSPIRACY:
        if word in text_lower:
            signals.append({'type': 'danger', 'icon': '🔴', 'text': f'Conspiracy buzzword: "{word}"'})
    for word in CREDIBLE:
        if word in text_lower:
            signals.append({'type': 'good', 'icon': '✅', 'text': f'Credibility marker: "{word}"'})
    for word in EMOTIONAL:
        if word in text_lower:
            signals.append({'type': 'warning', 'icon': '⚡', 'text': f'Emotional trigger: "{word}"'})

    caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    if caps_ratio > 0.15:
        signals.append({'type': 'warning', 'icon': '🔠', 'text': f'Excessive CAPS ({caps_ratio*100:.0f}% uppercase)'})

    excl = text.count('!')
    if excl >= 2:
        signals.append({'type': 'warning', 'icon': '❗', 'text': f'Multiple exclamation marks ({excl})'})

    return signals[:8]  # cap at 8 signals


@app.route('/')
def index():
    return render_template('index.html', metadata=metadata)


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = (data or {}).get('text', '').strip()
    
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    if len(text) < 20:
        return jsonify({'error': 'Text too short. Please enter at least 20 characters.'}), 400
    if len(text) > 5000:
        return jsonify({'error': 'Text too long. Max 5000 characters.'}), 400
    
    result = analyze_text(text)
    return jsonify(result)


@app.route('/examples')
def examples():
    examples_data = [
        {
            'title': 'Political Conspiracy',
            'text': 'SHOCKING: Deep state operatives planning to overthrow government revealed by anonymous whistleblower, mainstream media covering up the truth',
            'expected': 'FAKE'
        },
        {
            'title': 'Health Misinformation',
            'text': 'Doctors dont want you to know this secret cure for cancer that big pharma has been suppressing for decades to protect their profits',
            'expected': 'FAKE'
        },
        {
            'title': 'Economic Report',
            'text': 'Federal Reserve raises interest rates by 25 basis points as inflation data shows consumer prices rose 0.4 percent in October according to government report',
            'expected': 'REAL'
        },
        {
            'title': 'Scientific Research',
            'text': 'Researchers publish new study in peer reviewed journal showing Mediterranean diet associated with reduced risk of cardiovascular disease',
            'expected': 'REAL'
        },
    ]
    return jsonify(examples_data)


if __name__ == '__main__':
    load_model()
    print("\n🚀 Starting Fake News Detector...")
    print("   Open: http://localhost:5000\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
