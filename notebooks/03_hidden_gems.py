import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the cleaned dataset
books = pd.read_csv("data/goodreads_cleaned.csv")

# 2. Calculate data-driven thresholds
rating_cutoff = books["rating"].quantile(0.75)
popularity_cutoff = books["numRatings"].quantile(0.75)
min_ratings = 100

# 3. Identify hidden gem candidates
gems = books[
    (books["rating"] >= rating_cutoff) &
    (books["numRatings"] >= min_ratings) &
    (books["numRatings"] < popularity_cutoff)
].copy()

print("Number of hidden gem candidates:", len(gems))

# 4. Calculate Bayesian weighted ratings
C = books["rating"].mean()
m = 100

v = gems["numRatings"]
R = gems["rating"]

gems["weighted_rating"] = (
    (v * R + m * C) / (v + m)
)

print("\nOriginal vs. weighted ratings:")

print(
    gems[
        ["title", "rating", "numRatings", "weighted_rating"]
    ]
    .sort_values("weighted_rating", ascending=False)
    .head(10)
    .to_string(index=False)
)

# 5. Calculate logarithmic scarcity score
gems["scarcity_score"] = 1 - (
    (np.log(gems["numRatings"]) - np.log(min_ratings))
    /
    (np.log(popularity_cutoff) - np.log(min_ratings))
)

print("\nScarcity score statistics:")
print(gems["scarcity_score"].describe())

# 6. Normalize weighted ratings
gems["quality_score"] = gems["weighted_rating"] / 5

# 7. Calculate the Hidden Gems Score
gems["hidden_gem_score"] = (
    0.9 * gems["quality_score"] +
    0.1 * gems["scarcity_score"]
)

# 8. Rank hidden gems
gems = gems.sort_values(
    "hidden_gem_score",
    ascending=False
)

# 9. Display the top 15 hidden gems
print("\nTop 15 Hidden Gems:")

print(
    gems[[
        "title",
        "rating",
        "numRatings",
        "weighted_rating",
        "scarcity_score",
        "hidden_gem_score"
    ]].head(15).to_string(index=False)
)

# 10. Sensitivity analysis of scoring weights
results = []

for quality_weight in [0.5, 0.7, 0.8, 0.9, 1.0]:

    scarcity_weight = 1 - quality_weight

    gems["test_score"] = (
        quality_weight * gems["quality_score"] +
        scarcity_weight * gems["scarcity_score"]
    )

    top_50 = gems.nlargest(50, "test_score")

    results.append({
        "quality_weight": quality_weight,
        "scarcity_weight": scarcity_weight,
        "mean_rating": top_50["rating"].mean(),
        "mean_weighted_rating": top_50["weighted_rating"].mean(),
        "median_ratings_count": top_50["numRatings"].median(),
        "mean_scarcity_score": top_50["scarcity_score"].mean()
    })

sensitivity_results = pd.DataFrame(results)

print("\nScoring Sensitivity Analysis:")
print(sensitivity_results.round(4).to_string(index=False))

# 11. Visualize scoring sensitivity
plt.figure(figsize=(10, 6))

plt.plot(
    sensitivity_results["quality_weight"],
    sensitivity_results["mean_weighted_rating"],
    marker="o",
    color="steelblue"
)

plt.axvline(
    0.9,
    color="red",
    linestyle="--",
    label="Selected quality weight"
)

plt.title("Effect of Quality Weight on Hidden Gems Ranking")
plt.xlabel("Quality Weight")
plt.ylabel("Mean Weighted Rating of Top 50 Books")
plt.legend()

plt.tight_layout()

plt.savefig(
    "visualizations/scoring_sensitivity.png",
    dpi=300
)

plt.close()

# 12. Visualize hidden gems within the full dataset
plt.figure(figsize=(10, 6))

plt.scatter(
    books["numRatings"],
    books["rating"],
    alpha=0.08,
    s=10,
    color="gray",
    label="All books"
)

plt.scatter(
    gems["numRatings"],
    gems["rating"],
    alpha=0.4,
    s=15,
    color="teal",
    label="Hidden gem candidates"
)

plt.axhline(
    rating_cutoff,
    color="red",
    linestyle="--"
)

plt.axvline(
    popularity_cutoff,
    color="red",
    linestyle="--"
)

plt.axvline(
    min_ratings,
    color="orange",
    linestyle="--"
)

plt.xscale("log")

plt.title("Identifying Hidden Gems in Goodreads Data")
plt.xlabel("Number of Ratings (Log Scale)")
plt.ylabel("Average Rating")
plt.legend()

plt.tight_layout()

plt.savefig(
    "visualizations/hidden_gems_selection.png",
    dpi=300
)

plt.show()

# 13. Export final results
gems = gems.drop(columns=["test_score"], errors="ignore")

gems.to_csv(
    "data/goodreads_hidden_gems.csv",
    index=False
)

gems.head(50).to_csv(
    "data/goodreads_top_50_gems.csv",
    index=False
)

sensitivity_results.to_csv(
    "data/scoring_sensitivity.csv",
    index=False
)

print("\nFinal Hidden Gems Score results saved!")





