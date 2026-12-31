
import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load cleaned books and hidden gems
books = pd.read_csv("data/goodreads_cleaned.csv")
gems = pd.read_csv("data/goodreads_hidden_gems.csv")

# 2. Handle missing recommendation features
books["description"] = books["description"].fillna("")
books["genre_text"] = books["genre_text"].fillna("")
books["series"] = books["series"].fillna("")
books["language"] = books["language"].fillna("Unknown")

# 3. Exclude books without content features
books = books[
    (books["description"] != "") |
    (books["genre_text"] != "")
].copy()

books = books.reset_index(drop=True)

print("Books available for recommendations:", len(books))
print("Hidden gem candidates:", len(gems))

# 4. Combine descriptions and emphasize genres
books["combined_features"] = (
    books["description"] + " " +
    (books["genre_text"] + " ") * 3
)

# 5. Convert text into numerical features
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2,
    dtype=np.float32
)

tfidf_matrix = tfidf.fit_transform(
    books["combined_features"]
)

print("\nTF-IDF matrix shape:", tfidf_matrix.shape)
print("Number of text features:", len(tfidf.get_feature_names_out()))
print("Non-zero values:", tfidf_matrix.nnz)


# 6. Normalize series names
def normalize_series(series):

    if pd.isna(series):
        return ""

    series = str(series).lower().strip()

    # Remove book numbers from series names
    series = re.sub(r"\s*#.*$", "", series)

    return series.strip()


books["normalized_series"] = books["series"].apply(
    normalize_series
)


# 7. Create a reusable recommendation function
def recommend_books(
    title,
    top_n=10,
    hidden_gems=False,
    exclude_same_series=True,
    similarity_weight=0.8,
    same_language=True
):

    # Find the selected book
    matches = books.index[
        books["title"].str.lower() == title.lower().strip()
    ]

    # Handle titles that are not found
    if len(matches) == 0:
        print("Book not found.")
        return pd.DataFrame()

    book_index = matches[0]
    selected_book = books.loc[book_index]

    # Calculate cosine similarity
    similarity_scores = cosine_similarity(
        tfidf_matrix[book_index],
        tfidf_matrix
    ).flatten()

    # Create recommendation results
    recommendations = books[[
        "bookId",
        "title",
        "author",
        "series",
        "normalized_series",
        "language",
        "primary_genre",
        "rating",
        "numRatings"
    ]].copy()

    recommendations["similarity_score"] = similarity_scores

    # Exclude the selected book
    recommendations = recommendations.drop(index=book_index)

    # Exclude other records with the same title
    recommendations = recommendations[
        recommendations["title"].str.lower()
        != selected_book["title"].lower()
    ]

    # Exclude books with no shared text features
    recommendations = recommendations[
        recommendations["similarity_score"] > 0
    ]

    # Exclude samples, guides and collections
    unwanted_titles = (
        r"sampler|box\s*set|boxed\s*set|"
        r"tribute guide|guide to the|"
        r"complete novels|complete collection|"
        r"complete series|complete works"
    )

    recommendations = recommendations[
        ~recommendations["title"].str.contains(
            unwanted_titles,
            case=False,
            na=False
        )
    ]

    # Exclude books from the same series
    selected_series = selected_book["normalized_series"]

    if exclude_same_series and selected_series != "":
        recommendations = recommendations[
            recommendations["normalized_series"]
            != selected_series
        ]

    # Filter recommendations by language
    selected_language = selected_book["language"]

    if same_language and pd.notna(selected_language):

        if selected_language not in ["", "Unknown"]:

            recommendations = recommendations[
                recommendations["language"].str.lower().str.strip()
                == selected_language.lower().strip()
            ]

    # 8. Hidden gem recommendation mode
    if hidden_gems:

        recommendations = recommendations.merge(
            gems[["bookId", "hidden_gem_score"]],
            on="bookId",
            how="inner"
        )

        # Combine content similarity with Hidden Gems Score
        recommendations["final_score"] = (
            similarity_weight *
            recommendations["similarity_score"]
            +
            (1 - similarity_weight) *
            recommendations["hidden_gem_score"]
        )

    else:

        recommendations["final_score"] = (
            recommendations["similarity_score"]
        )

    # 9. Rank recommendations
    recommendations = recommendations.sort_values(
        "final_score",
        ascending=False
    )

    # Remove repeated title-author combinations
    recommendations = recommendations.drop_duplicates(
        subset=["title", "author"]
    )

    return recommendations.head(top_n)


# 10. Test both recommendation modes
if __name__ == "__main__":

    test_titles = [
        "The Hunger Games",
        "Pride and Prejudice",
        "To Kill a Mockingbird"
    ]

    for title in test_titles:

        print("\n" + "=" * 70)
        print("SELECTED BOOK:", title)
        print("=" * 70)

        # Standard recommendations
        print("\nSimilar Books:")

        similar_books = recommend_books(
            title,
            top_n=5
        )

        if not similar_books.empty:

            print(
                similar_books[[
                    "title",
                    "primary_genre",
                    "language",
                    "rating",
                    "numRatings",
                    "similarity_score"
                ]].round(4).to_string(index=False)
            )

        # Hidden gem recommendations
        print("\nHidden Gem Recommendations:")

        hidden_books = recommend_books(
            title,
            top_n=5,
            hidden_gems=True
        )

        if not hidden_books.empty:

            print(
                hidden_books[[
                    "title",
                    "primary_genre",
                    "language",
                    "rating",
                    "numRatings",
                    "similarity_score",
                    "hidden_gem_score",
                    "final_score"
                ]].round(4).to_string(index=False)
            )

