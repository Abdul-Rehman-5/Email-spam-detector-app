# =========================
# 1. IMPORT LIBRARIES
# =========================
import pandas as pd
import re
import string
import pickle
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =========================
# 2. DOWNLOAD NLTK DATA
# =========================
nltk.download('stopwords')

# =========================
# 3. LOAD DATASET
# =========================
df = pd.read_csv("spam.csv")

# =========================
# 4. LABEL ENCODING
# =========================
df['Category'] = df['Category'].map({'ham': 0, 'spam': 1})

# =========================
# 5. TEXT PREPROCESSING (IMPROVED)
# =========================
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    
    # remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # KEEP numbers (important for spam signals)
    
    # remove punctuation only
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    words = text.split()
    
    words = [
        ps.stem(word)
        for word in words
        if word not in stop_words and len(word) > 2
    ]
    
    return " ".join(words)

df['cleaned'] = df['Message'].apply(clean_text)

# =========================
# 6. FEATURES & LABELS
# =========================
X = df['cleaned']
y = df['Category']

# =========================
# 7. TF-IDF (STRONG VERSION)
# =========================
tfidf = TfidfVectorizer(
    max_features=7000,
    ngram_range=(1,3),   # BIG improvement
    min_df=1,
    max_df=0.95
)

X = tfidf.fit_transform(X).toarray()

# =========================
# 8. TRAIN-TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 9. TRAIN MODEL (NAIVE BAYES)
# =========================
model = MultinomialNB()
model.fit(X_train, y_train)

# =========================
# 10. PREDICTIONS
# =========================
y_pred = model.predict(X_test)

# =========================
# 11. EVALUATION
# =========================
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# =========================
# 12. SAVE MODEL + VECTORIZER
# =========================
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(tfidf, open("vectorizer.pkl", "wb"))

print("\nModel and vectorizer saved!")