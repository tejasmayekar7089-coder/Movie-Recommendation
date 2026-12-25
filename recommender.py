"""Content-based movie recommendation engine using TF-IDF & Cosine Similarity.

This module is intentionally decoupled from the Streamlit UI so it can be
tested and reused independently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from data_loader import DatasetBundle


@dataclass(frozen=True)
class MovieRecommendation:
    """Structured recommendation record returned by :class:`MovieRecommender`."""

    movie_id: int
    title: str
    clean_title: str
    release_year: Optional[int]
    genres: list[str]
    genres_display: str
    avg_rating: Optional[float]
    rating_count: int
    similarity_score: float


def build_feature_text(row: pd.Series) -> str:
    """Combine movie genres, community tags/descriptions, and title tokens.

    Genres are repeated twice to give genre alignment strong influence in the
    TF-IDF representation while still leveraging tags and title terms.
    """
    genres_tokens = " ".join(row.get("genres_list", []))
    tags_text = str(row.get("tags_text", "") or "").strip()
    clean_title = str(row.get("clean_title", "") or "").strip()
    parts = [genres_tokens, genres_tokens, tags_text, clean_title]
    return " ".join(part for part in parts if part).strip()


class MovieRecommender:
    """Content-based recommender built on TF-IDF vectors and cosine similarity."""

    def __init__(self, bundle: DatasetBundle) -> None:
        self.bundle = bundle
        self.movies = bundle.movies.copy()
        self.has_ratings = bundle.has_ratings
        self.has_tags = bundle.has_tags

        self.movies["combined_features"] = self.movies.apply(
            build_feature_text, axis=1
        )
        # Fallback to raw title if combined_features is somehow empty
        empty_mask = self.movies["combined_features"].str.strip() == ""
        self.movies.loc[empty_mask, "combined_features"] = self.movies.loc[
            empty_mask, "title"
        ]

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.movies["combined_features"]
        )

        # Lookup maps for fast title/id resolution
        self._id_to_idx: dict[int, int] = {
            int(mid): int(idx)
            for idx, mid in enumerate(self.movies["movieId"].tolist())
        }
        self._title_to_idx: dict[str, int] = {
            str(title).lower(): int(idx)
            for idx, title in enumerate(self.movies["title"].tolist())
        }

    @property
    def movie_count(self) -> int:
        return len(self.movies)

    def get_all_genres(self) -> list[str]:
        """Return sorted unique genres across the dataset."""
        genres: set[str] = set()
        for glist in self.movies["genres_list"]:
            genres.update(glist)
        return sorted(genres)

    def get_year_range(self) -> tuple[int, int]:
        """Return ``(min_year, max_year)`` for movies with a parsed release year."""
        years = self.movies["release_year"].dropna()
        if years.empty:
            return (1900, 2025)
        return int(years.min()), int(years.max())

    def resolve_movie_index(
        self,
        movie_id: Optional[int] = None,
        title: Optional[str] = None,
    ) -> int:
        """Resolve a movie by ``movie_id`` or exact ``title`` to its row index."""
        if movie_id is not None and int(movie_id) in self._id_to_idx:
            return self._id_to_idx[int(movie_id)]
        if title is not None:
            key = title.strip().lower()
            if key in self._title_to_idx:
                return self._title_to_idx[key]
            # Partial fallback if exact title not matched
            matches = self.search_movies(title, limit=1)
            if not matches.empty:
                matched_id = int(matches.iloc[0]["movieId"])
                return self._id_to_idx[matched_id]
        raise ValueError(
            f"Movie not found (movie_id={movie_id!r}, title={title!r})."
        )

    def compute_similarity_scores(self, movie_index: int) -> np.ndarray:
        """Compute cosine similarity between ``movie_index`` and all movies."""
        if movie_index < 0 or movie_index >= self.movie_count:
            raise IndexError(f"movie_index {movie_index} out of bounds.")
        scores = cosine_similarity(
            self.tfidf_matrix[movie_index], self.tfidf_matrix
        ).flatten()
        return scores

    def _row_to_recommendation(
        self, row: pd.Series, similarity_score: float = 0.0
    ) -> MovieRecommendation:
        year_val = row["release_year"]
        release_year = int(year_val) if pd.notna(year_val) else None
        rating_val = row["avg_rating"]
        avg_rating = (
            round(float(rating_val), 2)
            if self.has_ratings and pd.notna(rating_val)
            else None
        )
        return MovieRecommendation(
            movie_id=int(row["movieId"]),
            title=str(row["title"]),
            clean_title=str(row["clean_title"]),
            release_year=release_year,
            genres=list(row["genres_list"]),
            genres_display=str(row["genres_display"]),
            avg_rating=avg_rating,
            rating_count=int(row["rating_count"]),
            similarity_score=round(float(similarity_score), 4),
        )

    def get_movie_details(
        self, movie_id: Optional[int] = None, title: Optional[str] = None
    ) -> MovieRecommendation:
        """Return structured metadata for a single movie."""
        idx = self.resolve_movie_index(movie_id=movie_id, title=title)
        return self._row_to_recommendation(self.movies.iloc[idx], similarity_score=1.0)

    def recommend(
        self,
        movie_id: Optional[int] = None,
        title: Optional[str] = None,
        top_n: int = 10,
    ) -> list[MovieRecommendation]:
        """Return the top ``top_n`` content-similar movies for a selected movie."""
        idx = self.resolve_movie_index(movie_id=movie_id, title=title)
        scores = self.compute_similarity_scores(idx)

        # Exclude the selected movie itself
        scores[idx] = -1.0

        # Sort by similarity descending, then by rating_count / avg_rating as tie-breakers
        ranked_indices = np.argsort(-scores, kind="mergesort")[:top_n]
        return [
            self._row_to_recommendation(self.movies.iloc[i], similarity_score=scores[i])
            for i in ranked_indices
            if scores[i] >= 0
        ]

    def search_movies(self, query: str, limit: int = 30) -> pd.DataFrame:
        """Search movies by case-insensitive title substring."""
        q = (query or "").strip()
        if not q:
            return self.movies.head(limit).copy()

        mask = self.movies["title"].str.contains(q, case=False, regex=False, na=False)
        results = self.movies[mask].copy()
        if results.empty:
            return results

        # Prioritize prefix matches and higher rating counts
        starts_with = results["clean_title"].str.lower().str.startswith(q.lower())
        results = results.assign(_starts=starts_with)
        sort_cols = ["_starts", "rating_count", "title"]
        ascending = [False, False, True]
        results = results.sort_values(by=sort_cols, ascending=ascending).drop(
            columns=["_starts"]
        )
        return results.head(limit).copy()

    def filter_by_genre(
        self,
        genre: str,
        min_rating: float = 0.0,
        year_range: Optional[tuple[int, int]] = None,
        sort_by: str = "rating",
        limit: int = 40,
    ) -> list[MovieRecommendation]:
        """Filter movies by a single genre and optional rating/year criteria."""
        if not genre or genre == "All":
            df = self.movies.copy()
        else:
            mask = self.movies["genres_list"].map(lambda gs: genre in gs)
            df = self.movies[mask].copy()

        if year_range is not None:
            min_y, max_y = year_range
            df = df[
                df["release_year"].notna()
                & (df["release_year"] >= min_y)
                & (df["release_year"] <= max_y)
            ]

        if self.has_ratings and min_rating > 0:
            df = df[df["avg_rating"].notna() & (df["avg_rating"] >= min_rating)]

        if sort_by == "rating" and self.has_ratings:
            df = df.sort_values(
                by=["avg_rating", "rating_count", "title"],
                ascending=[False, False, True],
                na_position="last",
            )
        elif sort_by == "popularity" and self.has_ratings:
            df = df.sort_values(
                by=["rating_count", "avg_rating", "title"],
                ascending=[False, False, True],
                na_position="last",
            )
        elif sort_by == "year":
            df = df.sort_values(
                by=["release_year", "rating_count", "title"],
                ascending=[False, False, True],
                na_position="last",
            )
        else:
            df = df.sort_values(by=["title"], ascending=[True])

        return [
            self._row_to_recommendation(row)
            for _, row in df.head(limit).iterrows()
        ]

    def get_top_rated(
        self,
        min_votes: int = 50,
        genre: Optional[str] = None,
        limit: int = 24,
    ) -> list[MovieRecommendation]:
        """Return top-rated movies if rating information is available."""
        if not self.has_ratings:
            return []

        df = self.movies[
            self.movies["avg_rating"].notna()
            & (self.movies["rating_count"] >= min_votes)
        ].copy()

        if genre and genre != "All":
            df = df[df["genres_list"].map(lambda gs: genre in gs)]

        df = df.sort_values(
            by=["avg_rating", "rating_count", "title"],
            ascending=[False, False, True],
        )
        return [
            self._row_to_recommendation(row)
            for _, row in df.head(limit).iterrows()
        ]

    def get_featured_movies(self, limit: int = 8) -> list[MovieRecommendation]:
        """Return notable movies for the Home showcase."""
        if self.has_ratings:
            df = self.movies[
                self.movies["avg_rating"].notna() & (self.movies["rating_count"] >= 100)
            ].copy()
            if df.empty:
                df = self.movies[self.movies["avg_rating"].notna()].copy()
            df = df.sort_values(
                by=["avg_rating", "rating_count"],
                ascending=[False, False],
            )
        else:
            df = self.movies.copy()

        return [
            self._row_to_recommendation(row)
            for _, row in df.head(limit).iterrows()
        ]
