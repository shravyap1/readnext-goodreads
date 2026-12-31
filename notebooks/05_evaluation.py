
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import importlib
import ast
import time

from sklearn.feature_extraction.text import TfidfVectorizer

# 1. Import our existing recommendation engine
engine = importlib.import_module("04_recommender")

books = engine.books
gems = engine.gems
recommend_books = engine.recommend_books

# 2. Store the improved TF-IDF matrix
improved_matrix = engine.tfidf_matrix

# 3. Build the original baseline model
baseline_features = (
    books["description"] + " " +
    books["genre_text"]
)

baseline_vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2,
    dtype=np.float32
)

baseline_matrix = baseline_vectorizer.fit_transform(
    baseline_features
)

# 4. Prepare genre sets for evaluation
genre_lookup = {
    book_id: set(ast.literal_eval(genres))
    for book_id, genres in zip(
        books["bookId"],
        books["genres"]
    )
}

hidden_gem_ids = set(gems["bookId"])

# 5. Select books from different genres
test_titles = [
    "The Hunger Games",
    "Pride and Prejudice",
    "To Kill a Mockingbird",
    "Harry Potter and the Order of the Phoenix",
    "Twilight",
    "The Book Thief",
    "Animal Farm",
    "The Great Gatsby",
    "The Hobbit",
    "The Fault in Our Stars",
    "Gone Girl",
    "The Da Vinci Code",
    "The Help",
    "The Kite Runner",
    "The Alchemist"
]

# 6. Calculate genre overlap using Jaccard similarity
def genre_overlap(genres_a, genres_b):

    union = genres_a | genres_b

    if not union:
        return np.nan

    return len(genres_a & genres_b) / len(union)


# 7. Define the models to compare
models = {
    "Baseline TF-IDF": {
        "matrix": baseline_matrix,
        "hidden_gems": False
    },
    "Genre-Weighted TF-IDF": {
        "matrix": improved_matrix,
        "hidden_gems": False
    },
    "Hidden Gems Hybrid": {
        "matrix": improved_matrix,
        "hidden_gems": True
    }
}

evaluation_results = []
recommendation_results = []

# 8. Evaluate each model
for model_name, config in models.items():

    print("\nEvaluating:", model_name)

    engine.tfidf_matrix = config["matrix"]

    for title in test_titles:

        matches = books[
            books["title"].str.lower() == title.lower()
        ]

        if matches.empty:
            continue

        selected_id = matches.iloc[0]["bookId"]
        selected_genres = genre_lookup[selected_id]

        # Measure recommendation query time
        start_time = time.perf_counter()

        results = recommend_books(
            title,
            top_n=10,
            hidden_gems=config["hidden_gems"]
        )

        elapsed_time = time.perf_counter() - start_time

        if results.empty:
            continue

        # Calculate genre overlap
        overlaps = [
            genre_overlap(
                selected_genres,
                genre_lookup[book_id]
            )
            for book_id in results["bookId"]
        ]

        # Calculate hidden gem rate
        hidden_gem_rate = (
            results["bookId"]
            .isin(hidden_gem_ids)
            .mean()
        )

        # Store evaluation metrics
        evaluation_results.append({
            "model": model_name,
            "query": title,
            "genre_overlap": pd.Series(
                overlaps, dtype=float
            ).mean(),
            "mean_rating": results["rating"].mean(),
            "median_popularity": results["numRatings"].median(),
            "hidden_gem_rate": hidden_gem_rate,
            "query_time_seconds": elapsed_time,
            "recommendation_count": len(results)
        })

        # Save individual recommendations
        results = results.copy()
        results["model"] = model_name
        results["query"] = title

        recommendation_results.append(results)

# Restore the improved model
engine.tfidf_matrix = improved_matrix

# 9. Create evaluation DataFrames
evaluation = pd.DataFrame(evaluation_results)

all_recommendations = pd.concat(
    recommendation_results,
    ignore_index=True
)

# 10. Summarize model performance
summary = (
    evaluation.groupby("model")
    .agg(
        queries_evaluated=("query", "nunique"),
        mean_genre_overlap=("genre_overlap", "mean"),
        mean_rating=("mean_rating", "mean"),
        median_popularity=("median_popularity", "median"),
        hidden_gem_rate=("hidden_gem_rate", "mean"),
        mean_query_time=("query_time_seconds", "mean")
    )
    .reset_index()
)

# 11. Calculate catalog coverage
coverage = (
    all_recommendations.groupby("model")["bookId"]
    .nunique()
    / len(books)
)

summary["catalog_coverage"] = (
    summary["model"].map(coverage)
)

print("\nModel Evaluation Summary:")
print(summary.round(4).to_string(index=False))

# 12. Save evaluation results
evaluation.to_csv(
    "data/recommendation_evaluation.csv",
    index=False
)

summary.to_csv(
    "data/model_comparison.csv",
    index=False
)

all_recommendations.to_csv(
    "data/evaluation_recommendations.csv",
    index=False
)

# 13. Visualize model comparison
sns.set_theme(style="whitegrid")

metrics = {
    "mean_genre_overlap": "Mean Genre Overlap",
    "mean_rating": "Mean Recommended Book Rating",
    "median_popularity": "Median Query-Level Popularity",
    "hidden_gem_rate": "Hidden Gem Recommendation Rate"
}

for metric, label in metrics.items():

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=summary,
        x="model",
        y=metric,
        color="steelblue"
    )

    plt.title(label + " by Recommendation Model")
    plt.xlabel("Recommendation Model")
    plt.ylabel(label)
    plt.xticks(rotation=15)

    if metric == "median_popularity":
        plt.yscale("log")

    plt.tight_layout()

    plt.savefig(
        f"visualizations/evaluation_{metric}.png",
        dpi=300
    )

    plt.close()

print("\nEvaluation results and visualizations saved!")
