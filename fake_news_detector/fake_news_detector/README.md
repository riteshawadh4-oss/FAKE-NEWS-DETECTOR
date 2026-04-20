# 🔍 VeritasAI — Fake News Detector

An end-to-end **Artificial Neural Network (ANN)** powered fake news detection web app built with Python, Flask, and scikit-learn.

---

## 🧠 Model Architecture

```
Input Text → Preprocessing → TF-IDF (5000 features, 1-2 grams)
           → Dense(256, ReLU)
           → Dense(128, ReLU)
           → Dense(64,  ReLU)
           → Softmax(2) → [REAL, FAKE]
```

- **Algorithm**: `MLPClassifier` (Multi-Layer Perceptron) — sklearn's ANN
- **Optimizer**: Adam (adaptive learning rate)
- **Regularization**: L2 (alpha=0.001) + Early Stopping
- **Vectorizer**: TF-IDF with sublinear_tf, bigrams, 5000 features
- **Test Accuracy**: **92.9%**

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train_model.py
```
This will train the ANN and save the model to `model/ann_model.pkl`.

### 3. Run the Web App
```bash
python app.py
```

Open your browser at **http://localhost:5000**

---

## 📁 Project Structure

```
fake_news_detector/
├── app.py              # Flask web application
├── train_model.py      # ANN model training script
├── requirements.txt    # Python dependencies
├── model/
│   ├── ann_model.pkl   # Trained model (generated)
│   └── metadata.pkl    # Model metadata (generated)
└── templates/
    └── index.html      # Beautiful dark UI
```

---

## 🔬 How It Works

1. **Text Preprocessing** — lowercase, remove punctuation, clean whitespace
2. **TF-IDF Vectorization** — converts text to 5000-dim numerical features using term frequency-inverse document frequency with unigrams and bigrams
3. **ANN Forward Pass** — 3 hidden layers with ReLU activations process the feature vector
4. **Softmax Output** — returns probability over [REAL, FAKE] classes
5. **Signal Detection** — heuristic analysis of sensational language, conspiracy buzzwords, credibility markers

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Web Framework | Flask |
| ML Model | scikit-learn MLPClassifier |
| Feature Extraction | TF-IDF Vectorizer |
| Language | Python 3.8+ |
| Frontend | HTML5, CSS3, Vanilla JS |

---

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| Accuracy | 92.9% |
| REAL Precision | 88% |
| FAKE Precision | 100% |
| REAL Recall | 100% |
| FAKE Recall | 86% |

---

## ⚙️ API Endpoint

**POST** `/predict`
```json
{ "text": "Your news headline here" }
```

**Response:**
```json
{
  "prediction": "FAKE",
  "fake_probability": 91.3,
  "real_probability": 8.7,
  "confidence": 91.3,
  "confidence_label": "Very High",
  "signals": [...],
  "word_count": 15
}
```
