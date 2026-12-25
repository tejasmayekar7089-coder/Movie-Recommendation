"""Automated tests for data loading, cleaning, TF-IDF, cosine similarity, and search."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_loader import (
    DatasetLoadError,
    clean_movies_dataframe,
    load_movielens_data,
)
from recommender import MovieRecommender


def test_clean_movies_handles_missing_duplicates_and_years() -> None:
    raw_movies = pd.DataFrame(
        {
            "movieId": [1, 1, 2, 3, None, 4],
            "title": [
                "Toy Story (1995)",
                "Toy Story (1995)",  # duplicate movieId
                "Jumanji (1995)",
                "Toy Story (1995)",  # duplicate title
                "Missing ID (2000)",
                "Untitled Film",
            ],
            "genres": [
                "Adventure|Animation|Children|Comedy|Fantasy",
                "Adventure|Animation",
                "Adventure|Children|Fantasy",
                "Comedy",
                "Drama",
                None,
            ],
        }
    )
    raw_ratings = pd.DataFrame(
        {
            "movieId": [1, 1, 2],
            "rating": [4.0, 5.0, 3.5],
        }
    )
    raw_tags = pd.DataFrame(
        {
            "movieId": [1, 1],
            "tag": ["pixar", "animation"],
        }
    )

    cleaned, has_ratings, has_tags, total_ratings = clean_movies_dataframe(
        raw_movies, raw_ratings, raw_tags
    )

    assert len(cleaned) == 3
    assert has_ratings is True
    assert has_tags is True
    assert total_ratings == 3

    toy = cleaned[cleaned["movieId"] == 1].iloc[0]
    assert toy["clean_title"] == "Toy Story"
    assert toy["release_year"] == 1995
    assert toy["avg_rating"] == 4.5
    assert toy["rating_count"] == 2
    assert "pixar" in toy["tags_text"]

    untitled = cleaned[cleaned["movieId"] == 4].iloc[0]
    assert pd.isna(untitled["release_year"])
    assert untitled["genres_list"] == []


def test_load_movielens_data_real_dataset() -> None:
    project_data_dir = (
        Path(__file__).resolve().parent.parent / "data"
    )
    bundle = load_movielens_data(data_dir=project_data_dir, auto_download=True)

    assert len(bundle.movies) > 9000
    assert bundle.has_ratings is True
    assert bundle.total_ratings > 90000
    assert (project_data_dir / "ml-latest-small" / "movies.csv").is_file()


def test_load_movielens_missing_without_download_raises(tmp_path: Path) -> None:
    with pytest.raises(DatasetLoadError):
        load_movielens_data(data_dir=tmp_path, auto_download=False)


def test_recommender_tfidf_similarity_search_and_filters() -> None:
    project_data_dir = (
        Path(__file__).resolve().parent.parent / "data"
    )
    bundle = load_movielens_data(data_dir=project_data_dir, auto_download=True)
    rec = MovieRecommender(bundle)

    # TF-IDF matrix shape check
    assert rec.tfidf_matrix.shape[0] == rec.movie_count
    assert rec.tfidf_matrix.shape[1] > 0

    # Cosine similarity check
    idx = rec.resolve_movie_index(title="Toy Story (1995)")
    scores = rec.compute_similarity_scores(idx)
    assert scores.shape == (rec.movie_count,)
    assert np.isclose(scores[idx], 1.0)

    # Top 10 recommendations check (excludes Toy Story itself)
    recs = rec.recommend(title="Toy Story (1995)", top_n=10)
    assert len(recs) == 10
    assert all(r.title != "Toy Story (1995)" for r in recs)
    assert all(0.0 <= r.similarity_score <= 1.0 for r in recs)

    # Search check
    search_df = rec.search_movies("Matrix", limit=10)
    assert not search_df.empty
    assert any("Matrix" in t for t in search_df["title"].tolist())

    # Genre filter check
    sci_fi = rec.filter_by_genre("Sci-Fi", min_rating=3.0, limit=15)
    assert len(sci_fi) > 0
    assert all("Sci-Fi" in m.genres for m in sci_fi)

    # Top rated check
    top_rated = rec.get_top_rated(min_votes=50, limit=10)
    assert len(top_rated) == 10
    assert all((m.avg_rating is not None and m.rating_count >= 50) for m in top_rated)
