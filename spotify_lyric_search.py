# spotify_lyric_search.py

import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download stopwords (first time only)
nltk.download('stopwords')

# -----------------------------
# Load Dataset
# -----------------------------
DATA_PATH = "data/spotify_lyrics.csv"

# -----------------------------
# Load Dataset (FIXED)
# -----------------------------
DATA_PATH = "data/spotify_lyrics.csv"

df = pd.read_csv(DATA_PATH)

# Map dataset columns to standard names
df = df[['song', 'artist', 'text']]
df.columns = ['track_name', 'artist_name', 'lyrics']

df.dropna(inplace=True)


df.dropna(inplace=True)

# -----------------------------
# Text Preprocessing
# -----------------------------
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

df['clean_lyrics'] = df['lyrics'].apply(preprocess)

# -----------------------------
# TF-IDF Vectorization
# -----------------------------
vectorizer = TfidfVectorizer(max_features=5000)
tfidf_matrix = vectorizer.fit_transform(df['clean_lyrics'])

# -----------------------------
# Prediction Function
# -----------------------------
def predict_song(lyric_snippet, top_k=3):
    cleaned_snippet = preprocess(lyric_snippet)
    snippet_vector = vectorizer.transform([cleaned_snippet])

    similarity_scores = cosine_similarity(snippet_vector, tfidf_matrix)[0]
    top_indices = similarity_scores.argsort()[-top_k:][::-1]

    results = []
    for idx in top_indices:
        results.append({
            "song": df.iloc[idx]['track_name'],
            "artist": df.iloc[idx]['artist_name'],
            "score": round(similarity_scores[idx], 3)
        })

    return results


# -----------------------------
# Test the Model
# -----------------------------
if __name__ == "__main__":
    query = "we were both young when I first saw you"
    results = predict_song(query)

print("\nTop Predictions:")
for i, res in enumerate(results, 1):
    print(f"{i}. {res['song']} - {res['artist']} (Score: {res['score']})")

    print("Input Lyric Snippet:")
    print(query)
    print("\nTop Predictions:")
results = predict_song(query)

for i, res in enumerate(results, 1):
    print(f"{i}. {res['song']} - {res['artist']} (Score: {res['score']})")



def evaluate_accuracy(sample_size=50, top_k=3):
    correct = 0
    samples = df.sample(sample_size)

    for _, row in samples.iterrows():
        predictions = predict_song(row['lyrics'][:150], top_k)

        for pred in predictions:
            # Match either song OR artist (robust evaluation)
            if (
                pred['song'].strip().lower() == row['track_name'].strip().lower()
                or pred['artist'].strip().lower() == row['artist_name'].strip().lower()
            ):
                correct += 1
                break

    accuracy = correct / sample_size
    print(f"\nTop-{top_k} Retrieval Accuracy:", round(accuracy * 100, 2), "%")


evaluate_accuracy()

