import pandas as pd

# 1. Load the dataset
df = pd.read_csv("data/goodreads_books.csv")

print("Original dataset shape:", df.shape)

# 2. Select useful columns
books = df[[
    "bookId",
    "title",
    "author",
    "series",
    "rating",
    "description",
    "language",
    "genres",
    "pages",
    "publishDate",
    "firstPublishDate",
    "numRatings",
    "ratingsByStars",
    "likedPercent",
    "awards",
    "coverImg"
]].copy()

print("Selected dataset shape:", books.shape)

# 3. Check missing values
print("\nMissing values:")
print(books.isna().sum())

# 4. Check duplicate rows
print("\nDuplicate rows:", books.duplicated().sum())

# 5. Check duplicate book IDs
print("Duplicate book IDs:", books["bookId"].duplicated().sum())

# 6. Remove duplicate records
books = books.drop_duplicates()

print("\nShape after removing duplicates:", books.shape)
print("Remaining duplicate book IDs:", books["bookId"].duplicated().sum())

# 7. Handle missing text values
books["series"] = books["series"].fillna("")
books["description"] = books["description"].fillna("")
books["language"] = books["language"].fillna("Unknown")
books["coverImg"] = books["coverImg"].fillna("")

print("\nRemaining missing values:")
print(books.isna().sum())

# 8. Inspect numeric columns
print("\nNumeric statistics:")
print(books[["rating", "numRatings", "likedPercent"]].describe())

# 9. Validate ratings and rating counts
before_cleaning = len(books)

books = books[
    (books["rating"] > 0) &
    (books["rating"] <= 5) &
    (books["numRatings"] > 0)
].copy()

print("\nBooks removed:", before_cleaning - len(books))
print("Shape after validating ratings:", books.shape)

# 10. Convert page counts to numeric values
books["pages"] = pd.to_numeric(
    books["pages"],
    errors="coerce"
)

# Replace invalid page counts with missing values
books.loc[books["pages"] <= 0, "pages"] = float("nan")

print("\nPage count statistics:")
print(books["pages"].describe())

# 11. Inspect genres and publication dates
print("\nGenre examples:")
print(books["genres"].head(10).to_string(index=False))

print("\nPublication date examples:")
print(books[["publishDate", "firstPublishDate"]].head(10))

# 12. Convert genre strings into Python lists
import ast

def parse_genres(value):
    try:
        genres = ast.literal_eval(value)

        if isinstance(genres, list):
            return genres

        return []

    except (ValueError, SyntaxError, TypeError):
        return []

books["genres"] = books["genres"].apply(parse_genres)

print("\nCleaned genre examples:")
print(books["genres"].head())

print("\nBooks without genres:")
print(books["genres"].apply(len).eq(0).sum())

# 13. Create genre features
books["genre_count"] = books["genres"].apply(len)

books["primary_genre"] = books["genres"].apply(
    lambda genres: genres[0] if genres else "Unknown"
)

print("\nGenre features:")
print(
    books[["title", "primary_genre", "genre_count"]].head(10)
)

print("\nMost common primary genres:")
print(books["primary_genre"].value_counts().head(10))

# 14. Clean text columns
text_columns = [
    "title",
    "author",
    "description",
    "series",
    "language"
]

for col in text_columns:
    books[col] = books[col].str.strip()

# 15. Create a text representation of genres
books["genre_text"] = books["genres"].apply(
    lambda genres: " ".join(genres)
)

print("\nGenre text examples:")
print(books["genre_text"].head())

# 16. Check recommendation feature coverage
print("\nBooks without descriptions:")
print(books["description"].eq("").sum())

print("\nBooks without both descriptions and genres:")
print(
    (
        books["description"].eq("") &
        books["genre_count"].eq(0)
    ).sum()
)

# 17. Save the cleaned dataset
books.to_csv(
    "data/goodreads_cleaned.csv",
    index=False
)

print("\nFinal cleaned dataset shape:", books.shape)
print("Cleaned dataset saved successfully!")

