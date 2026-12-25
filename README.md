# CineMatch – Movie Recommendation System

**InternCircle Project 05** — A content-based movie recommendation system and interactive discovery web application built with Python, scikit-learn, and Streamlit.

## Project Overview

CineMatch helps users discover films similar to movies they already enjoy. Instead of relying on collaborative user tracking or paid external APIs, it analyzes each movie's genres, community tags/descriptions, and title metadata using natural language processing and vector similarity to surface the closest content matches.

## Objectives

- Build an end-to-end content-based movie recommendation pipeline using real MovieLens data.
- Automatically download, validate, clean, and preprocess the dataset with clear manual fallback instructions.
- Separate machine learning and data-processing logic (`data_loader.py`, `recommender.py`) from the presentation layer (`app.py`).
- Deliver a dark, cinematic, responsive Streamlit interface for movie search, similarity recommendations, genre exploration, and top-rated discovery.

## Features

- **Home**: Project overview, live catalog metrics (indexed movies, genres, release span, total ratings), and featured movies with one-click similarity lookup.
- **Find Similar Movies**: Real-time title search and movie selector that returns the **top 10** most similar movies with release year, genres, community rating, and similarity match percentage.
- **Explore by Genre**: Filter the catalog by genre, release year range, minimum rating, and sort order (highest rated, most rated, newest, or alphabetical).
- **Top Rated Movies**: Community-ranked top films with configurable minimum vote threshold and genre filter (automatically enabled when `ratings.csv` is present).
- **Automatic & Offline-Safe Data Loading**: Downloads `ml-latest-small` automatically into `data/` on first run, or loads manually placed CSV files with descriptive error guidance if offline.

## Dataset Source

- **Dataset**: MovieLens Latest Small (`ml-latest-small`) provided by [GroupLens Research](https://grouplens.org/datasets/movielens/latest/).
- **Direct Archive**: `https://files.grouplens.org/datasets/movielens/ml-latest-small.zip`
- **Contents Used**:
  - `movies.csv`: Movie IDs, titles (with release years), and pipe-delimited genres.
  - `ratings.csv` *(optional)*: User ratings aggregated into per-movie average ratings and vote counts.
  - `tags.csv` *(optional)*: User-submitted tags aggregated into descriptive text features.

## Technology Stack

- **Language**: Python 3.10+
- **Web Framework**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-learn (`TfidfVectorizer`, `cosine_similarity`)
- **HTTP Client**: Requests

## How the Recommendation Algorithm Works

1. **Data Cleaning & Preprocessing** (`data_loader.py`):
   - Drops rows with missing `movieId` or `title` and removes duplicate IDs and normalized titles.
   - Extracts the 4-digit release year from titles (e.g., `Toy Story (1995)` → `Toy Story`, `1995`).
   - Parses pipe-delimited genres into structured lists and handles `(no genres listed)` gracefully.
   - Aggregates `avg_rating`, `rating_count`, and unique `tags_text` per movie when `ratings.csv` and `tags.csv` are available.
2. **Feature Engineering** (`recommender.py`):
   - Combines genres (weighted twice for stronger genre alignment), community tags, and clean title tokens into a unified text representation.
3. **TF-IDF Vectorization**:
   - Transforms combined feature strings into a sparse TF-IDF matrix using `TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)`.
4. **Cosine Similarity**:
   - Computes pairwise cosine similarity between the selected movie's TF-IDF vector and all indexed movies, excludes the selected movie itself, and returns the top 10 ranked matches.

## Installation Instructions

1. **Clone or open the project folder**:
   ```bash
   cd InternCircle_Project_05_Movie_Recommendation
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run Locally

```bash
streamlit run app.py
```

On the first launch, CineMatch automatically downloads `ml-latest-small.zip` into `data/ml-latest-small/`. If your machine is offline, download `ml-latest-small.zip` manually from GroupLens and extract it into `data/ml-latest-small/`.

## Deployment Instructions

### 1. Push to GitHub

Target repository: `InternCircle-Project-05-Movie-Recommendation` (branch: `main`).

```bash
git init
git branch -M main
git add .
git commit -m "Initial commit: CineMatch Movie Recommendation System"
git remote add origin https://github.com/<your-username>/InternCircle-Project-05-Movie-Recommendation.git
git push -u origin main
```

### 2. Deploy on Streamlit Community Cloud

1. Sign in to [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
2. Click **New app** and select:
   - **Repository**: `<your-username>/InternCircle-Project-05-Movie-Recommendation`
   - **Branch**: `main`
   - **Main file path**: `app.py`
3. Click **Deploy**. Streamlit Cloud will install `requirements.txt`, download the MovieLens small dataset into `data/` at startup, and launch CineMatch.
