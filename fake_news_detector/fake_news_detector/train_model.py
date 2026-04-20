"""
Fake News Detection - ANN Model Training
Uses sklearn MLPClassifier (Artificial Neural Network)
"""

import numpy as np
import pickle
import os
from sklearn.neural_network import MLPClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
import re

# ── Synthetic Dataset ──────────────────────────────────────────────────────────
FAKE_NEWS = [
    "SHOCKING: Scientists discover that drinking bleach cures cancer, Big Pharma hiding truth",
    "BREAKING: President secretly reptilian alien confirmed by anonymous source",
    "Vaccines contain microchips for government mind control, whistleblower reveals",
    "5G towers are spreading coronavirus, leaked documents prove connection",
    "Hollywood elites running child trafficking ring in pizza restaurant basement",
    "NASA admits moon landing was filmed in Hollywood studio by Stanley Kubrick",
    "Bill Gates funding population reduction through fake virus pandemic hoax",
    "Doctors DONT want you to know this one weird trick cures diabetes permanently",
    "URGENT: George Soros paying protesters 1500 dollars a day to riot in streets",
    "Secret cure for all diseases suppressed by pharmaceutical industry for 50 years",
    "Deep state planning to replace currency with digital chip implants by 2025",
    "Chemtrails proven to contain mind-altering chemicals says banned scientist",
    "Celebrity cloning farms discovered in underground bunkers across America",
    "Water fluoridation causes autism cover-up exposed by brave whistleblower",
    "FBI insider reveals Hillary Clinton murdered 47 people to hide email scandal",
    "Climate change hoax invented by globalists to destroy American economy",
    "Soros connected to Antifa funding through shell companies documents show",
    "Covid vaccine causes infertility secret trials reveal shocking results hidden",
    "Liberal media covering up massive voter fraud in all swing states evidence found",
    "Alien technology reverse engineered at Area 51 powering secret military weapons",
    "Local man discovers government is poisoning tap water to make people docile",
    "EXPOSED: Major hospital secretly euthanizing patients for organ harvesting profits",
    "Anonymous doctor warns flu shot contains live HIV virus hidden by CDC",
    "MUST SHARE before deleted: proof that elections are entirely rigged by elites",
    "Miracle cancer cure discovered but suppressed doctors who reveal it disappear",
    "Hollywood satanists ritually sacrifice children during annual secret ceremony",
    "New world order plans global internet shutdown to prevent truth from spreading",
    "Massive earthquake secretly triggered by HAARP weather weapon confirms insider",
    "Leaked Pentagon documents prove UFO invasion being planned for next year",
    "Sugar industry paid scientists to blame fat for heart disease for 50 years",
    "Shocking truth about sunscreen it actually causes cancer big pharma profits",
    "Your phone is listening to every conversation to sell you targeted ads proof",
    "BOMBSHELL: Top general reveals US military already fighting secret war on Mars",
    "Mainstream media celebrities are crisis actors hired by globalist think tanks",
    "Elite bankers admit to planning controlled demolition of global economy soon",
]

REAL_NEWS = [
    "Federal Reserve raises interest rates by 25 basis points amid inflation concerns",
    "Scientists publish new research on climate change effects in peer reviewed journal",
    "Parliament passes new infrastructure bill allocating 500 billion for road repairs",
    "Tech company announces quarterly earnings beating analyst expectations by 12 percent",
    "Health officials recommend updated Covid booster as new variant detected in region",
    "Supreme Court issues ruling on landmark voting rights case affecting five states",
    "Unemployment rate falls to 3.7 percent as job market continues steady recovery",
    "World leaders gather at UN summit to discuss global food security challenges",
    "NASA successfully launches new telescope to study distant galaxies and black holes",
    "Central bank governor warns of potential recession if inflation remains elevated",
    "University researchers develop new battery technology improving electric vehicle range",
    "International trade agreement signed between European Union and Southeast Asia bloc",
    "Local government announces plans to expand public transportation network citywide",
    "Medical researchers report promising results in Alzheimer's disease drug trial",
    "Stock markets declined on Friday following weak jobs report and rising bond yields",
    "Environmental agency releases annual report on air quality improvements in cities",
    "Education department announces increased funding for rural school districts program",
    "Technology giant faces antitrust investigation by European Union regulators",
    "Floods in southern states prompt federal emergency declaration and relief aid",
    "New study finds Mediterranean diet associated with lower risk of heart disease",
    "G7 nations pledge increased military aid to Ukraine in coordinated statement",
    "Independent audit reveals government agency overspent budget by 200 million dollars",
    "Scientists confirm discovery of new deep sea species near hydrothermal vents",
    "City council votes to approve new affordable housing development in downtown area",
    "Aviation authority grounds aircraft model pending safety inspection after incident",
    "Consumer price index rises 0.4 percent in October according to government data",
    "Senate committee holds hearing on social media regulation and youth mental health",
    "Researchers publish findings on microplastic contamination in ocean food chains",
    "Central Election Commission certifies results of gubernatorial race after recount",
    "Hospital systems report staffing shortages as healthcare workers leave profession",
    "Court orders company to pay 2 billion dollars in class action lawsuit settlement",
    "Meteorologists predict above-average hurricane season due to warm ocean temperatures",
    "Trade deficit narrows as exports increase and imports slow in third quarter data",
    "Public health officials launch vaccination campaign targeting vulnerable populations",
    "Sports federation bans athlete following positive test for banned performance substance",
]

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def build_dataset():
    texts = []
    labels = []
    
    # Augment dataset with variations
    for news in FAKE_NEWS:
        texts.append(preprocess_text(news))
        labels.append(1)  # 1 = FAKE
        # Light augmentation - add some noise versions
        words = news.split()
        if len(words) > 5:
            texts.append(preprocess_text(' '.join(words[1:])))
            labels.append(1)
    
    for news in REAL_NEWS:
        texts.append(preprocess_text(news))
        labels.append(0)  # 0 = REAL
        words = news.split()
        if len(words) > 5:
            texts.append(preprocess_text(' '.join(words[:-1])))
            labels.append(0)
    
    return np.array(texts), np.array(labels)

def train():
    print("=" * 60)
    print("  FAKE NEWS DETECTION - ANN MODEL TRAINING")
    print("=" * 60)
    
    texts, labels = build_dataset()
    print(f"\n📊 Dataset: {len(texts)} samples ({sum(labels==1)} fake, {sum(labels==0)} real)")
    
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"   Train: {len(X_train)} | Test: {len(X_test)}")
    
    # Build Pipeline: TF-IDF → ANN (MLPClassifier)
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words='english',
            sublinear_tf=True,
            min_df=1,
        )),
        ('ann', MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),   # 3-layer ANN
            activation='relu',
            solver='adam',
            alpha=0.001,                          # L2 regularization
            learning_rate='adaptive',
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            verbose=False,
        ))
    ])
    
    print("\n🧠 Training ANN model...")
    print("   Architecture: TF-IDF(5000) → Dense(256) → Dense(128) → Dense(64) → Softmax(2)")
    pipeline.fit(X_train, y_train)
    
    # Evaluation
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n✅ Training Complete!")
    print(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
    print("\n📈 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['REAL', 'FAKE']))
    
    cm = confusion_matrix(y_test, y_pred)
    print(f"📊 Confusion Matrix:\n{cm}")
    
    # Save model
    model_path = os.path.join(os.path.dirname(__file__), 'model', 'ann_model.pkl')
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)
    
    print(f"\n💾 Model saved to: {model_path}")
    
    # Save metadata
    meta = {
        'accuracy': float(accuracy),
        'n_train': int(len(X_train)),
        'n_test': int(len(X_test)),
        'architecture': '256→128→64',
        'features': 5000,
    }
    meta_path = os.path.join(os.path.dirname(__file__), 'model', 'metadata.pkl')
    with open(meta_path, 'wb') as f:
        pickle.dump(meta, f)
    
    return pipeline, accuracy

if __name__ == '__main__':
    train()
