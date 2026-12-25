"""CineMatch – Movie Recommendation System (Streamlit UI).

Content-based movie discovery application powered by MovieLens data,
TF-IDF vectorization, and cosine similarity.
"""

from __future__ import annotations

import streamlit as st

from data_loader import DatasetLoadError, load_movielens_data
from recommender import MovieRecommendation, MovieRecommender

SECTIONS = [
    "Home",
    "Find Similar Movies",
    "Explore by Genre",
    "Top Rated Movies",
]


@st.cache_resource(show_spinner="Loading MovieLens dataset and building TF-IDF index...")
def get_recommender() -> MovieRecommender:
    """Load the MovieLens dataset once and cache the fitted recommender."""
    bundle = load_movielens_data(auto_download=True)
    return MovieRecommender(bundle)


def _init_session_state() -> None:
    if "active_section" not in st.session_state:
        st.session_state["active_section"] = "Home"
    if "selected_movie_id" not in st.session_state:
        st.session_state["selected_movie_id"] = None


def _jump_to_similar(movie_id: int) -> None:
    """Callback to switch to Find Similar Movies for a chosen movie."""
    st.session_state["selected_movie_id"] = int(movie_id)
    st.session_state["active_section"] = "Find Similar Movies"


def _render_movie_card(
    movie: MovieRecommendation,
    key_prefix: str,
    show_similarity: bool = False,
    show_action: bool = True,
) -> None:
    """Render a consistent, accessible movie card using native Streamlit containers."""
    with st.container(border=True):
        header_cols = st.columns([4, 1], vertical_alignment="top")
        with header_cols[0]:
            year_label = f" ({movie.release_year})" if movie.release_year else ""
            st.markdown(f"**{movie.clean_title}**{year_label}")
        with header_cols[1]:
            if show_similarity:
                pct = int(round(movie.similarity_score * 100))
                st.badge(f"{pct}% match", color="orange")
            elif movie.avg_rating is not None:
                st.badge(f"{movie.avg_rating:.1f} / 5", icon=":material/star:", color="orange")

        # Genres row
        if movie.genres:
            genre_badges = " ".join(f":gray-badge[{g}]" for g in movie.genres[:4])
            if len(movie.genres) > 4:
                genre_badges += f" :gray-badge[+{len(movie.genres) - 4}]"
            st.markdown(genre_badges)
        else:
            st.caption("Unclassified genre")

        # Metadata row (rating when available, and match/votes)
        meta_parts: list[str] = []
        if movie.avg_rating is not None:
            meta_parts.append(f"Rating: {movie.avg_rating:.2f} / 5 ({movie.rating_count:,} votes)")
        if show_similarity and movie.release_year:
            meta_parts.append(f"Year: {movie.release_year}")
        if meta_parts:
            st.caption(" • ".join(meta_parts))

        if show_action:
            st.button(
                "Find similar",
                key=f"{key_prefix}_sim_{movie.movie_id}",
                icon=":material/movie_filter:",
                width="stretch",
                on_click=_jump_to_similar,
                args=(movie.movie_id,),
            )


def _render_card_grid(
    movies: list[MovieRecommendation],
    key_prefix: str,
    columns: int = 2,
    show_similarity: bool = False,
) -> None:
    """Display movie cards in a balanced multi-column grid."""
    if not movies:
        st.info("No movies matched your current filters.", title="No matches found")
        return

    for start in range(0, len(movies), columns):
        row_items = movies[start : start + columns]
        cols = st.columns(columns)
        for idx, movie in enumerate(row_items):
            with cols[idx]:
                _render_movie_card(
                    movie,
                    key_prefix=f"{key_prefix}_{start}_{idx}",
                    show_similarity=show_similarity,
                )


def _render_home(recommender: MovieRecommender) -> None:
    st.subheader("Welcome to CineMatch")
    st.markdown(
        "Discover films tailored to your taste. CineMatch analyzes **movie genres**, "
        "**community tags**, and **title metadata** from the MovieLens catalog using "
        "**TF-IDF vectorization** and **cosine similarity** to surface the closest "
        "content matches."
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Movies indexed", f"{recommender.movie_count:,}")
    with m2:
        st.metric("Unique genres", f"{len(recommender.get_all_genres())}")
    with m3:
        min_y, max_y = recommender.get_year_range()
        st.metric("Release span", f"{min_y}–{max_y}")
    with m4:
        ratings_label = (
            f"{recommender.bundle.total_ratings:,}"
            if recommender.has_ratings
            else "Unavailable"
        )
        st.metric("User ratings", ratings_label)

    st.divider()
    st.subheader("Featured movies")
    st.caption("Select any featured title to jump straight to its top 10 similar recommendations.")
    featured = recommender.get_featured_movies(limit=8)
    _render_card_grid(featured, key_prefix="home", columns=2)


def _render_find_similar(recommender: MovieRecommender) -> None:
    st.subheader("Find similar movies")
    st.caption("Search by title or pick a movie from the catalog to generate 10 content-based recommendations.")

    search_col, select_col = st.columns([1, 2], vertical_alignment="bottom")
    with search_col:
        query = st.text_input(
            "Search movie title",
            placeholder="e.g. Toy Story, Matrix, Inception...",
            key="similar_search_query",
        )

    matches_df = recommender.search_movies(query, limit=100) if query.strip() else recommender.movies
    if matches_df.empty:
        st.warning(
            f"No movies found matching '{query}'. Try a shorter keyword or clear the search box.",
            title="No matching titles",
        )
        return

    option_ids = matches_df["movieId"].astype(int).tolist()
    id_to_title = dict(zip(option_ids, matches_df["title"].tolist()))

    # Keep pre-selected movie if it's in the filtered list (or when search is empty)
    default_index = 0
    current_id = st.session_state.get("selected_movie_id")
    if current_id in option_ids:
        default_index = option_ids.index(current_id)

    with select_col:
        selected_id = st.selectbox(
            "Select a movie",
            options=option_ids,
            index=default_index,
            format_func=lambda mid: id_to_title[mid],
            key="similar_movie_select",
        )

    st.session_state["selected_movie_id"] = int(selected_id)
    selected_movie = recommender.get_movie_details(movie_id=selected_id)

    with st.container(border=True):
        st.caption("Selected movie")
        info_cols = st.columns([3, 1], vertical_alignment="center")
        with info_cols[0]:
            yr = f" ({selected_movie.release_year})" if selected_movie.release_year else ""
            st.markdown(f"### {selected_movie.clean_title}{yr}")
            if selected_movie.genres:
                st.markdown(" ".join(f":gray-badge[{g}]" for g in selected_movie.genres))
        with info_cols[1]:
            if selected_movie.avg_rating is not None:
                st.metric(
                    "Average rating",
                    f"{selected_movie.avg_rating:.2f} / 5",
                    f"{selected_movie.rating_count:,} votes",
                )

    st.divider()
    st.subheader("Top 10 similar recommendations")
    recommendations = recommender.recommend(movie_id=selected_id, top_n=10)
    _render_card_grid(
        recommendations,
        key_prefix="rec",
        columns=2,
        show_similarity=True,
    )


def _render_explore_genre(recommender: MovieRecommender) -> None:
    st.subheader("Explore by genre")
    st.caption("Filter the catalog by genre, release era, and rating.")

    genres = ["All"] + recommender.get_all_genres()
    min_year, max_year = recommender.get_year_range()

    f1, f2, f3 = st.columns([2, 2, 1.5])
    with f1:
        selected_genre = st.selectbox("Genre", options=genres, key="explore_genre")
    with f2:
        year_range = st.slider(
            "Release year",
            min_value=min_year,
            max_value=max_year,
            value=(min_year, max_year),
            key="explore_year_range",
        )
    with f3:
        sort_options = (
            ["rating", "popularity", "year", "title"]
            if recommender.has_ratings
            else ["year", "title"]
        )
        sort_labels = {
            "rating": "Highest rated",
            "popularity": "Most rated",
            "year": "Newest first",
            "title": "Title (A–Z)",
        }
        sort_by = st.selectbox(
            "Sort by",
            options=sort_options,
            format_func=lambda k: sort_labels[k],
            key="explore_sort",
        )

    min_rating = 0.0
    if recommender.has_ratings:
        min_rating = st.slider(
            "Minimum average rating",
            min_value=0.0,
            max_value=5.0,
            value=0.0,
            step=0.5,
            key="explore_min_rating",
        )

    results = recommender.filter_by_genre(
        genre=selected_genre,
        min_rating=min_rating,
        year_range=year_range,
        sort_by=sort_by,
        limit=30,
    )
    st.caption(f"Showing {len(results)} movies")
    _render_card_grid(results, key_prefix="genre", columns=2)


def _render_top_rated(recommender: MovieRecommender) -> None:
    st.subheader("Top rated movies")

    if not recommender.has_ratings:
        st.info(
            "Rating information (`ratings.csv`) is not available in the current dataset, "
            "so top-rated rankings are disabled.",
            title="Ratings unavailable",
        )
        return

    st.caption("Highest-rated movies from the MovieLens community, filtered by minimum vote threshold.")

    c1, c2 = st.columns([2, 2])
    with c1:
        genre = st.selectbox(
            "Filter by genre",
            options=["All"] + recommender.get_all_genres(),
            key="top_rated_genre",
        )
    with c2:
        min_votes = st.slider(
            "Minimum number of ratings",
            min_value=10,
            max_value=200,
            value=50,
            step=10,
            key="top_rated_min_votes",
        )

    top_movies = recommender.get_top_rated(
        min_votes=min_votes,
        genre=genre,
        limit=24,
    )
    _render_card_grid(top_movies, key_prefix="top", columns=2)


def main() -> None:
    st.set_page_config(
        page_title="CineMatch – Movie Recommendation System",
        page_icon=":material/theaters:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_session_state()

    with st.sidebar:
        st.markdown("## :material/theaters: CineMatch")
        st.caption("Movie Recommendation System")
        st.divider()

        st.radio(
            "Navigation",
            options=SECTIONS,
            key="active_section",
            label_visibility="collapsed",
        )

        st.divider()
        st.caption(
            "Powered by MovieLens, scikit-learn TF-IDF Vectorizer, and Cosine Similarity."
        )

    st.title("CineMatch – Movie Recommendation System")

    try:
        recommender = get_recommender()
    except DatasetLoadError as exc:
        st.error(str(exc), title="Dataset could not be loaded")
        st.stop()

    section = st.session_state["active_section"]
    if section == "Home":
        _render_home(recommender)
    elif section == "Find Similar Movies":
        _render_find_similar(recommender)
    elif section == "Explore by Genre":
        _render_explore_genre(recommender)
    elif section == "Top Rated Movies":
        _render_top_rated(recommender)


if __name__ == "__main__":
    main()
