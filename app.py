
import streamlit as st
import pandas as pd
import importlib
import sys
import ast
from pathlib import Path

# 1. Application configuration
st.set_page_config(
    page_title="ReadNext | The Reading Room",
    page_icon="📚",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "notebooks"))

# 2. Custom styling
st.markdown("""
<style>
    .block-container {
        max-width: 1250px;
        padding-top: 3rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        font-family: Georgia, serif !important;
        color: #F1E8D8 !important;
    }

    .brand {
        color: #D4B47C;
        font-size: 15px;
        letter-spacing: 5px;
        font-weight: bold;
    }

    .hero-title {
        font-family: Georgia, serif;
        font-size: clamp(32px, 5vw, 54px);
        line-height: 1.2;
        color: #F1E8D8;
        margin-top: 18px;
        margin-bottom: 15px;
    }

    .hero-subtitle {
        color: #A5B69A;
        font-size: 18px;
        line-height: 1.6;
    }

    .section-label {
        color: #D4B47C;
        letter-spacing: 3px;
        font-size: 12px;
        font-weight: bold;
        margin-top: 20px;
    }

    div[data-testid="stMetric"] {
        background-color: #242C25;
        border: 1px solid #394439;
        padding: 18px;
        border-radius: 12px;
    }

    div[data-testid="stMetricValue"] {
        color: #D4B47C;
        font-family: Georgia, serif;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #394439;
        border-radius: 12px;
    }

    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        padding: 10px 24px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 25px;
    }

    .stTabs [data-baseweb="tab"] {
        font-size: 16px;
        padding: 12px 8px;
    }

    .footer {
        text-align: center;
        color: #A5B69A;
        font-size: 12px;
        letter-spacing: 2px;
        padding: 25px;
    }
</style>
""", unsafe_allow_html=True)


# 3. Load recommendation engine
@st.cache_resource
def load_engine():
    return importlib.import_module("04_recommender")


with st.spinner("Preparing the reading room..."):
    engine = load_engine()

books = engine.books
gems = engine.gems

book_lookup = books.set_index("bookId")


# 4. Header
st.markdown("""
<div class="brand">READNEXT · THE READING ROOM</div>

<div class="hero-title">
    Between the pages,<br>
    find your next favorite.
</div>

<div class="hero-subtitle">
    Discover stories beyond the bestseller lists.
    A data-driven approach to finding books worth reading.
</div>
""", unsafe_allow_html=True)

st.write("")

col1, col2, col3 = st.columns(3)

col1.metric("Books Analyzed", "52,353")
col2.metric("Searchable Titles", f"{len(books):,}")
col3.metric("Hidden Gem Candidates", f"{len(gems):,}")

st.divider()


# 5. Application tabs
tab1, tab2, tab3 = st.tabs([
    "Discover",
    "Hidden Gems",
    "Behind the Data"
])


# 6. Book recommendation section
with tab1:

    st.markdown(
        '<div class="section-label">YOUR NEXT CHAPTER</div>',
        unsafe_allow_html=True
    )

    st.header("Find your next read")

    st.write(
        "Tell us what you've enjoyed reading, "
        "and discover stories with similar themes and genres."
    )

    # Search for a book
    search_query = st.text_input(
        "Search by book title",
        placeholder="e.g. The Hunger Games"
    )

    selected_title = None

    if search_query.strip():

        query = search_query.strip().lower()

        matches = books[
            books["title"].str.lower().str.contains(
                query,
                regex=False
            )
        ].copy()

        # Prioritize exact matches
        matches["exact_match"] = (
            matches["title"].str.lower() == query
        )

        matches = matches.sort_values(
            ["exact_match", "numRatings"],
            ascending=[False, False]
        )

        matching_titles = (
            matches["title"]
            .drop_duplicates()
            .head(100)
            .tolist()
        )

        if matching_titles:

            selected_title = st.selectbox(
                "Select your book",
                matching_titles
            )

        else:
            st.info("No matching books found.")

    mode = st.radio(
        "Discovery mode",
        ["Similar Books", "Hidden Gems"],
        horizontal=True
    )

    if mode == "Similar Books":
        st.caption(
            "Discover books with similar descriptions and genres."
        )
    else:
        st.caption(
            "Discover highly rated, lesser-known books "
            "that match your reading interests."
        )

    with st.expander("Customize your recommendations"):

        top_n = st.slider(
            "Number of recommendations",
            min_value=3,
            max_value=20,
            value=6
        )

        same_language = st.checkbox(
            "Recommend books in the same language",
            value=True
        )

        exclude_series = st.checkbox(
            "Exclude books from the same series",
            value=True
        )

        similarity_weight = 0.8

        if mode == "Hidden Gems":

            similarity_weight = st.slider(
                "Importance of content similarity",
                min_value=0.5,
                max_value=1.0,
                value=0.8,
                step=0.05
            )

    if st.button(
        "Discover your next read",
        type="primary"
    ):

        if selected_title is None:

            st.warning("Search for and select a book first.")

        else:

            with st.spinner("Searching the bookshelves..."):

                results = engine.recommend_books(
                    selected_title,
                    top_n=top_n,
                    hidden_gems=(mode == "Hidden Gems"),
                    exclude_same_series=exclude_series,
                    similarity_weight=similarity_weight,
                    same_language=same_language
                )

            st.session_state["recommendations"] = results
            st.session_state["result_mode"] = mode
            st.session_state["result_title"] = selected_title

    # Display saved recommendations
    if "recommendations" in st.session_state:

        results = st.session_state["recommendations"]
        result_mode = st.session_state["result_mode"]
        result_title = st.session_state["result_title"]

        st.divider()

        if results.empty:

            st.info("No recommendations found.")

        else:

            if result_mode == "Hidden Gems":
                st.header("Beyond the bestsellers")
            else:
                st.header("More stories to explore")

            st.caption(
                f"{result_mode} inspired by {result_title}"
            )

            # Display books in rows of three
            for start in range(0, len(results), 3):

                columns = st.columns(3)

                for column, (_, row) in zip(
                    columns,
                    results.iloc[start:start + 3].iterrows()
                ):

                    with column:

                        with st.container(border=True):

                            book_info = book_lookup.loc[
                                row["bookId"]
                            ]

                            cover = book_info["coverImg"]

                            if (
                                pd.notna(cover)
                                and str(cover).startswith(
                                    ("https://", "http://")
                                )
                            ):
                                st.image(cover, width=145)

                            else:
                                st.write("📖 Cover unavailable")

                            st.subheader(row["title"])

                            author = str(row["author"]).replace(
                                " (Goodreads Author)", ""
                            )

                            st.caption(author)

                            st.write(
                                f"**★ {row['rating']:.2f} / 5**"
                            )

                            st.caption(
                                f"{row['numRatings']:,} reader ratings"
                            )

                            st.write(
                                f"**Genre:** {row['primary_genre']}"
                            )

                            st.write(
                                f"**Content similarity:** "
                                f"{row['similarity_score']:.3f}"
                            )

                            if result_mode == "Hidden Gems":

                                st.write(
                                    f"**Hidden Gems Score:** "
                                    f"{row['hidden_gem_score']:.3f}"
                                )

                            with st.expander("About this book"):

                                st.write(
                                    book_info["description"]
                                    or "Description unavailable."
                                )

            st.caption(
                "Similarity scores measure shared text features, "
                "not the probability that you will enjoy a book."
            )


# 7. Hidden Gems Explorer
with tab2:

    st.markdown(
        '<div class="section-label">THE OVERLOOKED SHELF</div>',
        unsafe_allow_html=True
    )

    st.header("Discover hidden gems")

    st.write(
        "Explore highly rated books that receive "
        "comparatively less reader attention."
    )

    genre_options = sorted({
        genre
        for value in gems["genres"]
        for genre in ast.literal_eval(value)
    })

    filter1, filter2 = st.columns(2)

    with filter1:

        selected_genre = st.selectbox(
            "Genre",
            ["All Genres"] + genre_options
        )

        minimum_rating = st.slider(
            "Minimum average rating",
            min_value=4.23,
            max_value=5.0,
            value=4.23,
            step=0.01
        )

    with filter2:

        language_options = sorted(
            gems["language"].dropna().unique()
        )

        selected_language = st.selectbox(
            "Language",
            ["All Languages"] + language_options
        )

        maximum_ratings = st.slider(
            "Maximum reader ratings",
            min_value=100,
            max_value=int(gems["numRatings"].max()),
            value=int(gems["numRatings"].max())
        )

    filtered = gems[
        (gems["rating"] >= minimum_rating) &
        (gems["numRatings"] <= maximum_ratings)
    ].copy()

    if selected_genre != "All Genres":

        filtered = filtered[
            filtered["genres"].apply(
                lambda value:
                selected_genre in ast.literal_eval(value)
            )
        ]

    if selected_language != "All Languages":

        filtered = filtered[
            filtered["language"] == selected_language
        ]

    filtered = filtered.sort_values(
        "hidden_gem_score",
        ascending=False
    )

    st.metric("Matching Hidden Gems", f"{len(filtered):,}")

    display_data = filtered[[
        "title",
        "author",
        "primary_genre",
        "rating",
        "numRatings",
        "weighted_rating",
        "hidden_gem_score"
    ]].head(100).round(3)

    display_data = display_data.rename(columns={
        "title": "Title",
        "author": "Author",
        "primary_genre": "Genre",
        "rating": "Rating",
        "numRatings": "Reader Ratings",
        "weighted_rating": "Weighted Rating",
        "hidden_gem_score": "Hidden Gems Score"
    })

    st.dataframe(
        display_data,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Showing up to 100 matching books. "
        "Download the CSV for the complete filtered results."
    )

    st.download_button(
        "Download your discoveries",
        filtered.to_csv(index=False),
        file_name="readnext_hidden_gems.csv",
        mime="text/csv"
    )


# 8. Data and model insights
with tab3:

    st.markdown(
        '<div class="section-label">THE SCIENCE OF DISCOVERY</div>',
        unsafe_allow_html=True
    )

    st.header("Behind the data")

    st.write(
        "Explore the analysis, statistical findings, "
        "and recommendation algorithms behind ReadNext."
    )

    st.subheader("Key findings")

    c1, c2, c3 = st.columns(3)

    c1.metric("Genre Overlap", "61.56%", "+27.54 pp")
    c2.metric("Hidden Gems Mean Rating", "4.38 / 5")
    c3.metric("Mean Hybrid Query Time", "96 ms")

    st.caption(
        "Results from offline evaluation across 14 book queries. "
        "Query time excludes model initialization."
    )

    st.divider()

    st.subheader("Exploratory data analysis")

    charts = {
        "Rating Distribution":
            "rating_distribution.png",

        "Popularity Distribution":
            "popularity_distribution.png",

        "Ratings vs. Popularity":
            "ratings_vs_popularity.png",

        "Most Common Genres":
            "top_genres.png",

        "Highest-Rated Genres":
            "highest_rated_genres.png",

        "Book Length vs. Ratings":
            "pages_vs_ratings.png",

        "Hidden Gems Selection":
            "hidden_gems_selection.png",

        "Scoring Sensitivity Analysis":
            "scoring_sensitivity.png"
    }

    selected_chart = st.selectbox(
        "Explore a visualization",
        list(charts.keys())
    )

    chart_path = (
        BASE_DIR /
        "visualizations" /
        charts[selected_chart]
    )

    if chart_path.exists():
        st.image(str(chart_path))
    else:
        st.warning("Visualization unavailable.")

    st.divider()

    st.subheader("Statistical analysis")

    c1, c2 = st.columns(2)

    c1.metric(
        "Rating vs. Popularity",
        "-0.0769"
    )

    c2.metric(
        "Book Length vs. Rating",
        "0.0716"
    )

    st.write(
        "Spearman correlation analysis revealed very weak "
        "relationships between book ratings, popularity, "
        "and book length."
    )

    st.divider()

    st.subheader("Recommendation model evaluation")

    comparison_path = (
        BASE_DIR / "data" / "model_comparison.csv"
    )

    if comparison_path.exists():

        comparison = pd.read_csv(comparison_path)

        st.dataframe(
            comparison.round(4),
            hide_index=True,
            use_container_width=True
        )

    evaluation_charts = [
        "evaluation_mean_genre_overlap.png",
        "evaluation_mean_rating.png",
        "evaluation_median_popularity.png",
        "evaluation_hidden_gem_rate.png"
    ]

    for start in range(0, len(evaluation_charts), 2):

        columns = st.columns(2)

        for column, filename in zip(
            columns,
            evaluation_charts[start:start + 2]
        ):

            path = BASE_DIR / "visualizations" / filename

            if path.exists():

                with column:
                    st.image(str(path))

    with st.expander("How ReadNext works"):

        st.markdown("""
        - Data cleaning and preprocessing with pandas
        - Exploratory data analysis
        - Statistical correlation analysis
        - Bayesian weighted ratings
        - Logarithmic scarcity scoring
        - Scoring sensitivity analysis
        - TF-IDF natural language processing
        - Cosine similarity
        - Hybrid recommendation ranking
        - Jaccard genre overlap evaluation
        """)

    with st.expander("Dataset and limitations"):

        st.write(
            "ReadNext uses the Goodreads Best Books Ever "
            "dataset collected in 2020. Popularity and "
            "ratings reflect this historical dataset."
        )

        st.write(
            "The dataset is not representative of every "
            "book on Goodreads."
        )

        st.write(
            "Evaluation uses proxy metrics rather than "
            "ground-truth relevance or actual user satisfaction. "
            "High reader ratings do not establish factual "
            "accuracy or objective quality."
        )

        st.write(
            "Title and series filters are heuristic and "
            "may not identify every alternative edition "
            "or companion book."
        )


# 9. Footer
st.divider()

st.markdown("""
<div class="footer">
    READNEXT · EVERY STORY DESERVES TO BE DISCOVERED
    <br><br>
    Built with Python, pandas, scikit-learn & Streamlit
</div>
""", unsafe_allow_html=True)
