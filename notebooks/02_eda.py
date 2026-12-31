import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the cleaned dataset
books = pd.read_csv("data/goodreads_cleaned.csv")

# 2. Set visualization style
sns.set_theme(style="whitegrid")

# 3. Inspect cleaned data
print("Dataset shape:", books.shape)

print("\nSummary statistics:")
print(
    books[["rating", "numRatings", "pages", "likedPercent"]]
    .describe()
)

# 4. Distribution of average book ratings
plt.figure(figsize=(10, 6))

sns.histplot(
    data=books,
    x="rating",
    bins=30,
    kde=True,
    color="steelblue"
)

plt.title("Distribution of Goodreads Book Ratings")
plt.xlabel("Average Rating")
plt.ylabel("Number of Books")

plt.tight_layout()

plt.savefig(
    "visualizations/rating_distribution.png",
    dpi=300
)

plt.show()

# 5. Distribution of book popularity
plt.figure(figsize=(10, 6))

sns.histplot(
    data=books,
    x="numRatings",
    bins=40,
    log_scale=True,
    color="teal"
)

plt.title("Distribution of Goodreads Book Popularity")
plt.xlabel("Number of Ratings (Log Scale)")
plt.ylabel("Number of Books")

plt.tight_layout()

plt.savefig(
    "visualizations/popularity_distribution.png",
    dpi=300
)

plt.show()

# 6. Relationship between ratings and popularity
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=books,
    x="numRatings",
    y="rating",
    alpha=0.2,
    s=12,
    color="steelblue"
)

plt.xscale("log")

plt.title("Relationship Between Book Ratings and Popularity")
plt.xlabel("Number of Ratings (Log Scale)")
plt.ylabel("Average Rating")

plt.tight_layout()
plt.savefig(
    "visualizations/ratings_vs_popularity.png",
    dpi=300
)

plt.show()

# 7. Measure correlation between ratings and popularity
spearman_corr = books["rating"].corr(
    books["numRatings"],
    method="spearman"
)

print("\nSpearman correlation:", round(spearman_corr, 4))

# 8. Analyze genre frequency
import ast

books["genres"] = books["genres"].apply(ast.literal_eval)

genre_books = books.explode("genres")

genre_books = genre_books.dropna(subset=["genres"])

genre_counts = genre_books["genres"].value_counts().head(15)

print("\nTop 15 most common genres:")
print(genre_counts)

# 9. Visualize the most common genres
plt.figure(figsize=(10, 7))

sns.barplot(
    x=genre_counts.values,
    y=genre_counts.index,
    color="steelblue"
)

plt.title("Top 15 Most Common Goodreads Genres")
plt.xlabel("Number of Books")
plt.ylabel("Genre")

plt.tight_layout()

plt.savefig(
    "visualizations/top_genres.png",
    dpi=300
)

plt.show()

# 10. Calculate average ratings and popularity by genre
genre_stats = (
    genre_books.groupby("genres")
    .agg(
        book_count=("bookId", "nunique"),
        average_rating=("rating", "mean"),
        median_ratings_count=("numRatings", "median")
    )
    .reset_index()
)

# Keep genres with at least 100 books
genre_stats = genre_stats[
    genre_stats["book_count"] >= 100
]

# Sort genres by average rating
top_rated_genres = genre_stats.sort_values(
    "average_rating",
    ascending=False
).head(15)

print("\nTop 15 highest-rated genres:")
print(top_rated_genres.to_string(index=False))

# 11. Visualize highest-rated genres
plt.figure(figsize=(10, 7))

sns.barplot(
    data=top_rated_genres,
    x="average_rating",
    y="genres",
    color="teal"
)

# Add a reference line for the overall average rating
plt.axvline(
    books["rating"].mean(),
    color="red",
    linestyle="--",
    label="Overall average rating"
)

plt.title("Top 15 Highest-Rated Goodreads Genres")
plt.xlabel("Average Rating")
plt.ylabel("Genre")
plt.xlim(0, 5)
plt.legend()

plt.tight_layout()

plt.savefig(
    "visualizations/highest_rated_genres.png",
    dpi=300
)

plt.show()

# 12. Analyze book length
page_books = books.dropna(subset=["pages"]).copy()

# Calculate the 99th percentile
page_cutoff = page_books["pages"].quantile(0.99)

print("\n99th-percentile page count:", page_cutoff)

# Exclude extreme page counts for visualization only
page_plot = page_books[
    page_books["pages"] <= page_cutoff
]
# 13. Visualize book length and ratings
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=page_plot,
    x="pages",
    y="rating",
    alpha=0.2,
    s=12,
    color="purple"
)

plt.title("Relationship Between Book Length and Ratings")
plt.xlabel("Number of Pages")
plt.ylabel("Average Rating")

plt.tight_layout()

plt.savefig(
    "visualizations/pages_vs_ratings.png",
    dpi=300
)

plt.show()
# 14. Calculate Spearman correlation
page_corr = page_books["pages"].corr(
    page_books["rating"],
    method="spearman"
)

print(
    "\nSpearman correlation between pages and ratings:",
    round(page_corr, 4)
)

# 15. Determine data-driven hidden gem thresholds
rating_cutoff = books["rating"].quantile(0.75)
popularity_cutoff = books["numRatings"].quantile(0.75)
min_ratings = 100

print("\nHidden Gems Thresholds:")
print("Minimum average rating:", rating_cutoff)
print("Minimum number of ratings:", min_ratings)
print("Maximum number of ratings:", popularity_cutoff)

# 16. Identify potential hidden gems
candidates = books[
    (books["rating"] >= rating_cutoff) &
    (books["numRatings"] >= min_ratings) &
    (books["numRatings"] < popularity_cutoff)
].copy()

print("\nNumber of potential hidden gems:", len(candidates))

print(
    "Percentage of dataset:",
    round(len(candidates) / len(books) * 100, 2)
)

print("\nHidden gem candidate statistics:")
print(candidates[["rating", "numRatings"]].describe())








