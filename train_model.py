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

nltk.download('punkt')
nltk.download('stopwords')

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
