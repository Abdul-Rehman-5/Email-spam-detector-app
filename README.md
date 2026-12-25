# Email spam detector

A web app that tells spam from normal messages and shows how confident it is. It uses TF-IDF features and a Naive Bayes classifier.

## Results

Measured on 1,115 messages that were held out from training:

- **Accuracy:** 97.0%
- **Precision on spam:** 99% (only 1 normal message was flagged as spam)
- **Recall on spam:** 79% (117 of 149 spam messages were caught)

It rarely flags a normal message by mistake, but it misses about one spam message in five.

## Run it

```bash
git clone https://github.com/Abdul-Rehman-5/Email-spam-detector-app.git
cd Email-spam-detector-app
pip install -r requirements.txt
streamlit run app.py
```

To train it again, run `python Spam_detect.py`.

## Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit app |
| `Spam_detect.py` | Cleans the text, trains the model and prints the scores |
| `spam.csv` | The labelled messages |
| `model.pkl, vectorizer.pkl` | The trained model and its TF-IDF vectorizer |

## Limitations

- The training messages are short and in English, so long emails and other languages may be judged wrongly.
- The vectorizer was fitted before the data was split, so the scores may be slightly optimistic.
