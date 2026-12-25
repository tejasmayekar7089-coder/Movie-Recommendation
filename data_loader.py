"""Dataset loading, downloading, and preprocessing for CineMatch.

Downloads and caches the MovieLens small dataset (ml-latest-small) into the
local ``data/`` directory, cleans movie metadata, extracts release years, and
aggregates optional ratings and community tags without fabricating records.
"""

from __future__ import annotations

import logging
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

MOVIELENS_SMALL_URL = (
    "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
)
MOVIELENS_PAGE_URL = "https://grouplens.org/datasets/movielens/latest/"
DATASET_DIR_NAME = "ml-latest-small"
YEAR_PATTERN = re.compile(r"\((\d{4})\)\s*$")


class DatasetLoadError(RuntimeError):
    """Raised when the MovieLens dataset cannot be downloaded or loaded."""


@dataclass(frozen=True)
class DatasetBundle:
    """Container for the cleaned MovieLens dataset and metadata."""

    movies: pd.DataFrame
    has_ratings: bool
    has_tags: bool
    source_dir: Path
    total_ratings: int = 0


def get_default_data_dir() -> Path:
    """Return the project-relative ``data/`` directory path."""
    return Path(__file__).resolve().parent / "data"


def _find_dataset_files(data_dir: Path) -> Optional[Path]:
    """Locate a directory containing ``movies.csv`` inside ``data_dir``."""
    candidates = [
        data_dir / DATASET_DIR_NAME,
        data_dir,
    ]
    for candidate in candidates:
        if (candidate / "movies.csv").is_file():
            return candidate
    return None


def download_movielens_small(
    data_dir: Path,
    url: str = MOVIELENS_SMALL_URL,
    timeout: int = 30,
) -> Path:
    """Download and extract ``ml-latest-small.zip`` into ``data_dir``.

    Raises:
        DatasetLoadError: If downloading or extracting fails.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / f"{DATASET_DIR_NAME}.zip"

    try:
        response = requests.get(url, stream=True, timeout=timeout)
        response.raise_for_status()
        with zip_path.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    fh.write(chunk)
    except requests.RequestException as exc:
        if zip_path.exists():
            zip_path.unlink(missing_ok=True)
        raise DatasetLoadError(
            "Unable to download the MovieLens dataset automatically.\n"
            f"Reason: {exc}\n\n"
            "Manual setup instructions:\n"
            f"1. Download ml-latest-small.zip from {MOVIELENS_SMALL_URL} "
            f"(or {MOVIELENS_PAGE_URL}).\n"
            f"2. Extract its contents into: {data_dir / DATASET_DIR_NAME}\n"
            "3. Ensure movies.csv (and optionally ratings.csv, tags.csv) "
            "are present in that folder, then reload the app."
        ) from exc

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)
    except zipfile.BadZipFile as exc:
        raise DatasetLoadError(
            f"Downloaded archive at {zip_path} is corrupted: {exc}"
        ) from exc
    finally:
        if zip_path.exists():
            zip_path.unlink(missing_ok=True)

    dataset_dir = _find_dataset_files(data_dir)
    if dataset_dir is None:
        raise DatasetLoadError(
            f"Extracted archive into {data_dir}, but movies.csv was not found."
        )
    return dataset_dir


def _extract_title_and_year(raw_title: str) -> tuple[str, Optional[int]]:
    """Split a MovieLens title like ``Toy Story (1995)`` into title and year."""
    title = str(raw_title).strip()
    match = YEAR_PATTERN.search(title)
    if not match:
        return title, None
    year = int(match.group(1))
    clean_title = YEAR_PATTERN.sub("", title).strip()
    return clean_title or title, year


def _parse_genres(raw_genres: object) -> list[str]:
    """Convert pipe-delimited MovieLens genres into a clean list."""
    if pd.isna(raw_genres):
        return []
    text = str(raw_genres).strip()
    if not text or text.lower() == "(no genres listed)":
        return []
    return [g.strip() for g in text.split("|") if g.strip() and g.strip().lower() != "(no genres listed)"]


def clean_movies_dataframe(
    movies_df: pd.DataFrame,
    ratings_df: Optional[pd.DataFrame] = None,
    tags_df: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, bool, bool, int]:
    """Clean MovieLens data, remove duplicates, and merge optional ratings/tags.

    Returns:
        Tuple of (cleaned_df, has_ratings, has_tags, total_ratings).
    """
    required_cols = {"movieId", "title", "genres"}
    missing = required_cols - set(movies_df.columns)
    if missing:
        raise DatasetLoadError(
            f"movies.csv is missing required columns: {sorted(missing)}"
        )

    df = movies_df.copy()

    # Drop rows with missing movieId or title, and coerce movieId to integer
    df = df.dropna(subset=["movieId", "title"])
    df["movieId"] = pd.to_numeric(df["movieId"], errors="coerce")
    df = df.dropna(subset=["movieId"])
    df["movieId"] = df["movieId"].astype(int)

    df["title"] = df["title"].astype(str).str.strip()
    df = df[df["title"] != ""]
    df["genres"] = df["genres"].fillna("(no genres listed)").astype(str).str.strip()

    # Deduplicate by movieId first, then by normalized title
    df = df.drop_duplicates(subset=["movieId"], keep="first")
    df["_norm_title"] = df["title"].str.lower()
    df = df.drop_duplicates(subset=["_norm_title"], keep="first").drop(
        columns=["_norm_title"]
    )

    # Extract clean title and release year
    extracted = df["title"].map(_extract_title_and_year)
    df["clean_title"] = extracted.map(lambda pair: pair[0])
    df["release_year"] = extracted.map(lambda pair: pair[1])
    df["genres_list"] = df["genres"].map(_parse_genres)
    df["genres_display"] = df["genres_list"].map(
        lambda gs: ", ".join(gs) if gs else "Unclassified"
    )

    has_ratings = False
    total_ratings = 0
    if ratings_df is not None and not ratings_df.empty:
        if {"movieId", "rating"}.issubset(ratings_df.columns):
            ratings_clean = ratings_df[["movieId", "rating"]].dropna()
            ratings_clean["movieId"] = pd.to_numeric(
                ratings_clean["movieId"], errors="coerce"
            )
            ratings_clean["rating"] = pd.to_numeric(
                ratings_clean["rating"], errors="coerce"
            )
            ratings_clean = ratings_clean.dropna()
            if not ratings_clean.empty:
                has_ratings = True
                total_ratings = int(len(ratings_clean))
                agg = (
                    ratings_clean.groupby("movieId", as_index=False)["rating"]
                    .agg(avg_rating="mean", rating_count="count")
                )
                agg["movieId"] = agg["movieId"].astype(int)
                agg["avg_rating"] = agg["avg_rating"].round(2)
                df = df.merge(agg, on="movieId", how="left")
                df["rating_count"] = df["rating_count"].fillna(0).astype(int)

    if not has_ratings:
        df["avg_rating"] = pd.NA
        df["rating_count"] = 0

    has_tags = False
    if tags_df is not None and not tags_df.empty:
        if {"movieId", "tag"}.issubset(tags_df.columns):
            tags_clean = tags_df[["movieId", "tag"]].dropna()
            tags_clean["movieId"] = pd.to_numeric(
                tags_clean["movieId"], errors="coerce"
            )
            tags_clean["tag"] = tags_clean["tag"].astype(str).str.strip()
            tags_clean = tags_clean[tags_clean["tag"] != ""].dropna(subset=["movieId"])
            if not tags_clean.empty:
                has_tags = True
                tags_clean["movieId"] = tags_clean["movieId"].astype(int)
                tag_agg = (
                    tags_clean.groupby("movieId")["tag"]
                    .apply(lambda vals: " ".join(dict.fromkeys(vals.tolist())))
                    .reset_index(name="tags_text")
                )
                df = df.merge(tag_agg, on="movieId", how="left")
                df["tags_text"] = df["tags_text"].fillna("")

    if not has_tags:
        df["tags_text"] = ""

    df = df.reset_index(drop=True)
    return df, has_ratings, has_tags, total_ratings


def load_movielens_data(
    data_dir: Optional[Path] = None,
    auto_download: bool = True,
) -> DatasetBundle:
    """Load and clean the MovieLens dataset from ``data_dir``.

    Downloads ``ml-latest-small`` automatically if it is not already present
    and ``auto_download`` is True.
    """
    target_dir = Path(data_dir) if data_dir is not None else get_default_data_dir()
    dataset_dir = _find_dataset_files(target_dir)

    if dataset_dir is None:
        if not auto_download:
            raise DatasetLoadError(
                f"MovieLens dataset not found in {target_dir}. "
                f"Please place movies.csv in {target_dir / DATASET_DIR_NAME}."
            )
        logger.info("Downloading MovieLens small dataset to %s...", target_dir)
        dataset_dir = download_movielens_small(target_dir)

    movies_path = dataset_dir / "movies.csv"
    ratings_path = dataset_dir / "ratings.csv"
    tags_path = dataset_dir / "tags.csv"

    try:
        movies_df = pd.read_csv(movies_path)
    except Exception as exc:
        raise DatasetLoadError(
            f"Failed to read {movies_path}: {exc}"
        ) from exc

    ratings_df = None
    if ratings_path.is_file():
        try:
            ratings_df = pd.read_csv(ratings_path)
        except Exception as exc:
            logger.warning("Could not read ratings.csv (%s); continuing without ratings.", exc)

    tags_df = None
    if tags_path.is_file():
        try:
            tags_df = pd.read_csv(tags_path)
        except Exception as exc:
            logger.warning("Could not read tags.csv (%s); continuing without tags.", exc)

    cleaned_df, has_ratings, has_tags, total_ratings = clean_movies_dataframe(
        movies_df=movies_df,
        ratings_df=ratings_df,
        tags_df=tags_df,
    )

    return DatasetBundle(
        movies=cleaned_df,
        has_ratings=has_ratings,
        has_tags=has_tags,
        source_dir=dataset_dir,
        total_ratings=total_ratings,
    )
