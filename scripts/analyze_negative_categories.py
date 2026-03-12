import pandas as pd

# Load business ready table
df = pd.read_csv("data/processed/business_ready_reviews.csv")

# Keep rows with valid sentiment and category
df = df.dropna(subset=["predicted_sentiment", "product_category_english"]).copy()

# Filter only negative reviews
negative_df = df[df["predicted_sentiment"] == "negative"].copy()

# Count negative reviews by category
result = (
    negative_df.groupby("product_category_english")
    .size()
    .reset_index(name="negative_review_count")
    .sort_values("negative_review_count", ascending=False)
)

print("\nTop categories with most negative reviews:\n")
print(result.head(20))

# Save result
result.to_csv("outputs/negative_reviews_by_category.csv", index=False)

print("\nSaved to outputs/negative_reviews_by_category.csv")