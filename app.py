# =========================
# 1. IMPORT LIBRARIES
# =========================
import streamlit as st
import pickle
import re
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# =========================
# 2. LOAD MODEL & VECTORIZER
# =========================
model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("vectorizer.pkl", "rb"))

# =========================
# 3. NLTK SETUP
# =========================
nltk.download('stopwords')
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# =========================
# 4. CLEANING FUNCTION (IMPROVED)
# =========================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)  # remove URLs
    text = text.translate(str.maketrans('', '', string.punctuation))  # remove punctuation only
    
    words = text.split()
    words = [
        ps.stem(word)
        for word in words
        if word not in stop_words and len(word) > 2
    ]
    
    return " ".join(words)

# =========================
# 5. PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Spam Detector",
    page_icon="📧",
    layout="centered"
)

# =========================
# 6. CUSTOM STYLING
# =========================
st.markdown("""
<style>
.main-title {
    font-size: 36px;
    font-weight: bold;
    text-align: center;
    color: #4CAF50;
}
.sub-text {
    text-align: center;
    color: gray;
    margin-bottom: 20px;
}
.result-box {
    padding: 15px;
    border-radius: 10px;
    font-size: 18px;
    text-align: center;
    margin-top: 20px;
}
</style>
""", unsafe_allow_html=True)

# =========================
# 7. UI DESIGN
# =========================
st.markdown('<div class="main-title">📧 Email Spam Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">Detect whether a message is Spam or Not using Machine Learning</div>', unsafe_allow_html=True)

user_input = st.text_area("✉️ Enter your email/message here:", height=150)

col1, col2 = st.columns(2)

with col1:
    check_btn = st.button("🔍 Analyze")

with col2:
    clear_btn = st.button("🧹 Clear")

if clear_btn:
    st.rerun()

if check_btn:
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a message first.")
    elif len(user_input.split()) < 2:
        st.warning("⚠️ Enter at least 2 words for better prediction")
    else:
        cleaned = clean_text(user_input)
        vector = tfidf.transform([cleaned]).toarray()
        
        prediction = model.predict(vector)[0]
        probability = model.predict_proba(vector)[0]

        spam_conf = probability[1] * 100
        ham_conf = probability[0] * 100

        # =========================
        # 8. RESULT DISPLAY
        # =========================
        if prediction == 1:
            st.markdown(
                f'<div class="result-box" style="background-color:#ff4d4d; color:white;">🚫 Spam Detected<br>Confidence: {spam_conf:.2f}%</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="result-box" style="background-color:#4CAF50; color:white;">✅ Not Spam<br>Confidence: {ham_conf:.2f}%</div>',
                unsafe_allow_html=True
            )

        # =========================
        # 9. CONFIDENCE BAR
        # =========================
        st.subheader("📊 Prediction Confidence")
        st.progress(int(max(spam_conf, ham_conf)))

        st.write(f"Spam Probability: {spam_conf:.2f}%")
        st.write(f"Not Spam Probability: {ham_conf:.2f}%")

# =========================
# 10. FOOTER
# =========================
st.markdown("---")
st.markdown("Built with ❤️ using Machine Learning & Streamlit")