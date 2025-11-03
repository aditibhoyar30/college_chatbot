import json
import pickle
import random
import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import os

# --- Ensure NLTK downloads to a writable directory ---
nltk_data_dir = os.path.join(os.getcwd(), 'nltk_data')
os.makedirs(nltk_data_dir, exist_ok=True)
nltk.data.path.append(nltk_data_dir)

# --- Download required NLTK resources if not present ---
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', download_dir=nltk_data_dir)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', download_dir=nltk_data_dir)

# --- Continue your normal code ---
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

# Load dataset
with open('intents.json') as f:
    data = json.load(f)

corpus = []
labels = []

for intent in data['intents']:
    for pattern in intent['patterns']:
        words = word_tokenize(pattern.lower())
        filtered = [stemmer.stem(w) for w in words if w not in stop_words and w.isalpha()]
        corpus.append(' '.join(filtered))
        labels.append(intent['tag'])

# Convert text → vectors
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(corpus)

# Train model
model = MultinomialNB()
model.fit(X, labels)

# Save model and vectorizer
with open('model.pkl', 'wb') as f:
    pickle.dump((vectorizer, model, data), f)

print("✅ Model trained and saved as model.pkl")
