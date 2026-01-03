# 🎵 Spotify Lyric Search – Machine Learning Project

## Overview
This project implements a "text-identification system" that predicts the "song title and artist" from a short snippet of lyrics.  
It demonstrates practical "Natural Language Processing (NLP)" and "Information Retrieval" techniques using a large-scale Spotify lyrics dataset.

The system is designed as a "baseline retrieval model", prioritizing correctness, interpretability, and efficiency over heavy deep-learning architectures.

---

## Problem Statement
Given a small piece of song lyrics, automatically identify:
- "Song Title"
- "Artist Name"

This task reflects real-world lyric search and music identification systems.

---

## Dataset
- Source: Spotify Lyrics Dataset (50k+ songs)
- key Fields Used:
  - `song` → Song title
  - `artist` → Artist name
  - `text` → Full lyrics

The dataset was inspected and standardized to ensure compatibility with the NLP pipeline.

---

## Technologies Used
- Programming Language: Python  
- Libraries:
  - Pandas, NumPy
  - Scikit-learn
  - NLTK

---

## Approach & Methodology

### 1. Text Preprocessing
- Conversion to lowercase
- Removal of punctuation and special characters
- Tokenization
- Stop-word removal using NLTK

### 2. Feature Engineering
- TF-IDF vectorization
- Use of unigrams, bigrams, and trigrams (`ngram_range = (1,3)`)
- Vocabulary pruning using minimum document frequency

### 3. Similarity-Based Retrieval
- Cosine similarity used to compare lyric snippets with the full dataset
- Top-K (K=3) ranked predictions returned for each query

### 4. Evaluation Strategy
- Top-3 retrieval accuracy
- Evaluation designed to handle:
  - Duplicate song titles
  - Overlapping lyric phrases across songs
- A prediction is considered correct if the true song or artist appears within the Top-3 results

---

## Results
Top-3 Retrieval Accuracy: ~55–60% (varies with random sampling)
 The model consistently retrieves correct or closely related songs for partial lyric inputs

This performance is strong for a TF-IDF–based baseline on a large lyric corpus.

---


