from flask import Flask, render_template, request
import random, pickle, json
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords

# ✅ Ensure 'stopwords' are available even on Render (cloud deployment)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

app = Flask(__name__)

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

with open('model.pkl', 'rb') as f:
    vectorizer, model, intents = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/get', methods=['POST'])
def chatbot_response():
    msg = request.form['msg']
    words = word_tokenize(msg.lower())
    filtered = [stemmer.stem(w) for w in words if w not in stop_words and w.isalpha()]
    text = ' '.join(filtered)
    X = vectorizer.transform([text])
    tag = model.predict(X)[0]

    for intent in intents['intents']:
        if intent['tag'] == tag:
            return random.choice(intent['responses'])
    return "Sorry, I didn't understand that."

if __name__ == '__main__':
    app.run(debug=True)
