
# ReadNext | Goodreads Hidden Gems & Recommendation Engine

ReadNext is a data-driven book discovery platform that helps readers find relevant, highly rated, and relatively overlooked books beyond traditional bestseller lists.

The project combines exploratory data analysis, statistical modeling, natural language processing, and content-based recommendation techniques into an interactive Streamlit application.

## Project Highlights

- Processed 52,478 raw Goodreads book records, retaining 52,353 cleaned records.
- Identified 6,874 potential hidden gems using data-driven selection criteria.
- Developed a custom ranking algorithm using Bayesian weighted ratings and logarithmic scarcity scoring.
- Built a content-based recommendation engine using TF-IDF and cosine similarity.
- Represented 51,797 book records using 20,000 numerical text features.
- Evaluated three recommendation approaches across 14 book queries.
- Improved mean genre overlap by approximately 81% compared with the baseline model.
- Developed an interactive Streamlit application with a bookstore-inspired interface.


## Application Features

### Book Recommender

- Search for books by title.
- Discover books with similar descriptions and genres.
- Receive personalized-to-title hidden gem recommendations.
- Customize recommendation counts and ranking weights.
- Filter recommendations by language and series.
- Explore book covers, descriptions, ratings, and similarity scores.

### Hidden Gems Explorer

- Discover highly rated books with relatively low popularity.
- Filter books by genre, language, rating, and rating count.
- Explore Bayesian weighted ratings and Hidden Gems Scores.
- Export filtered results as CSV files.

### Behind the Data

- Explore 12 analytical and evaluation visualizations.
- Review statistical findings.
- Compare recommendation models and their performance.

## Dataset

The project uses the Goodreads Best Books Ever dataset collected in 2020.

| Metric | Value |
|---|---:|
| Original records | 52,478 |
| Cleaned records | 52,353 |
| Data retained | 99.76% |
| Cleaned dataset features | 19 |
| Recommendation catalog | 51,797 |
| Hidden gem candidates | 6,874 |

The dataset includes book titles, authors, descriptions, genres, ratings, rating counts, languages, page counts, and other metadata.

## Data Preprocessing

The preprocessing pipeline includes:

- Duplicate detection and removal.
- Missing value handling.
- Numerical data validation.
- Removal of invalid ratings.
- Genre parsing and text standardization.
- Feature engineering for genre counts, primary genres, and combined content features.

Ambiguous publication dates were preserved rather than converted into potentially inaccurate historical dates.

## Exploratory Data Analysis

The analysis investigated:

- Distribution of average book ratings.
- Distribution of book popularity.
- Relationships between ratings and popularity.
- Genre representation and average genre ratings.
- Relationships between book length and ratings.
- Data-driven thresholds for hidden gem identification.

### Key Statistical Findings

| Statistic | Result |
|---|---:|
| Mean book rating | 4.027 |
| Median book rating | 4.03 |
| Median rating count | 2,322 |
| Mean rating count | 17,918 |
| Rating vs. popularity Spearman correlation | -0.0769 |
| Book length vs. rating Spearman correlation | 0.0716 |

The results indicate very weak monotonic relationships between average ratings, popularity, and book length.

### Rating Distribution

![Rating Distribution](visualizations/rating_distribution.png)

### Ratings vs. Popularity

![Ratings vs Popularity](visualizations/ratings_vs_popularity.png)

## Hidden Gems Ranking Algorithm

Hidden gem candidates satisfy three initial conditions:

- Average rating of at least 4.23.
- At least 100 reader ratings.
- Fewer than 9,408 reader ratings.

The rating and popularity cutoffs are calculated dynamically using dataset percentiles.

### Bayesian Weighted Rating

The algorithm adjusts average ratings toward the overall dataset mean to reduce the influence of small rating samples.

Weighted Rating = (vR + mC) / (v + m)

Where:

- R = original average rating
- v = number of ratings
- C = overall dataset mean rating
- m = prior strength

### Logarithmic Scarcity Score

A logarithmic transformation accounts for the highly skewed distribution of rating counts and assigns higher scarcity scores to less popular books.

### Final Hidden Gems Score

Hidden Gems Score = 0.9 × Normalized Weighted Rating + 0.1 × Scarcity Score

Five weighting configurations were evaluated through sensitivity analysis before selecting the 90/10 configuration as a practical balance between rating reliability and scarcity.

![Hidden Gems Selection](visualizations/hidden_gems_selection.png)

![Scoring Sensitivity](visualizations/scoring_sensitivity.png)

## Recommendation Engine

ReadNext uses content-based filtering to recommend books based on descriptions and genre information.

### NLP Pipeline

1. Combine book descriptions and genre labels.
2. Increase the influence of genre information.
3. Apply TF-IDF vectorization.
4. Represent books using sparse numerical feature vectors.
5. Calculate cosine similarity on demand.
6. Filter and rank recommendations.

The TF-IDF matrix contains:

- 51,797 book records
- 20,000 text features
- 3,789,560 nonzero values
- Approximately 99.63% sparsity

On-demand similarity calculations avoid constructing a memory-intensive all-pairs similarity matrix.

### Recommendation Modes

**Similar Books**

Ranks books using cosine similarity between TF-IDF feature vectors.

**Hidden Gems**

Combines content similarity with the custom Hidden Gems Score.

Final Score = 0.8 × Cosine Similarity + 0.2 × Hidden Gems Score

The similarity weight can be adjusted through the application.

## Model Evaluation

Three recommendation approaches were compared using the top 10 recommendations across 14 evaluated book queries.

| Metric | Baseline TF-IDF | Genre-Weighted TF-IDF | Hidden Gems Hybrid |
|---|---:|---:|---:|
| Mean genre overlap | 34.02% | 61.56% | 44.84% |
| Mean recommended rating | 3.995 | 3.927 | 4.378 |
| Median query-level popularity | 7,551 | 15,121 | 2,352 |
| Hidden gem rate | 15.00% | 6.43% | 100% |
| Mean query time | 113 ms | 113 ms | 96 ms |

### Evaluation Findings

- Genre weighting improved mean genre overlap by approximately 81% relative to the baseline.
- Hidden Gems recommendations achieved approximately 11.5% higher mean ratings than genre-weighted recommendations.
- The hybrid model reduced median query-level popularity by approximately 84.4% compared with genre-weighted recommendations.
- Mean hybrid recommendation query time was approximately 96 milliseconds after model initialization on the development machine.

![Genre Overlap Evaluation](visualizations/evaluation_mean_genre_overlap.png)

![Rating Evaluation](visualizations/evaluation_mean_rating.png)

![Popularity Evaluation](visualizations/evaluation_median_popularity.png)

## Technologies Used

- Python
- pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- scikit-learn
- Streamlit
- Git and GitHub

## Project Structure

    readnext-goodreads/
    ├── .streamlit/
    │   └── config.toml
    ├── data/
    ├── notebooks/
    │   ├── 01_preprocessing.py
    │   ├── 02_eda.py
    │   ├── 03_hidden_gems.py
    │   ├── 04_recommender.py
    │   └── 05_evaluation.py
    ├── visualizations/
    ├── app.py
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## Installation and Setup

Clone the repository and navigate to the project directory.

Install the required dependencies:

    python3 -m pip install -r requirements.txt

Download the Goodreads Best Books Ever dataset from its original distribution source.

Place the dataset in the data directory and rename it:

    data/goodreads_books.csv

Run the preprocessing and analysis pipeline from the project root:

    python3 notebooks/01_preprocessing.py
    python3 notebooks/02_eda.py
    python3 notebooks/03_hidden_gems.py
    python3 notebooks/04_recommender.py
    python3 notebooks/05_evaluation.py

Launch the Streamlit application:

    python3 -m streamlit run app.py

Open the application at:

    http://localhost:8501

Raw and processed book-level datasets are excluded from the repository pending verification of redistribution permissions.

## Limitations

- The dataset reflects historical Goodreads ratings collected in 2020.
- The Best Books Ever list is not representative of the entire Goodreads catalog.
- Reader ratings do not establish objective literary quality or factual accuracy.
- TF-IDF captures lexical similarity rather than deep semantic understanding.
- English stop-word processing may reduce performance for other languages.
- Genre overlap is a proxy metric, not a measure of recommendation accuracy or actual reader satisfaction.
- The evaluation uses a limited sample of 14 book queries.
- The 100% hidden gem rate is expected because the hybrid model restricts recommendations to eligible candidates.
- Metadata-based filters may not identify every duplicate edition, collection, or companion book.

## Future Improvements

- Semantic recommendations using sentence embeddings.
- Collaborative filtering using individual user interactions.
- Larger-scale recommendation evaluation.
- Human relevance assessments.
- Improved edition deduplication and series filtering.
- Personalized reader profiles.
- Updated book metadata and ratings.

## Author

Shravya Parampalli

Data Science Student | San Jose State University
