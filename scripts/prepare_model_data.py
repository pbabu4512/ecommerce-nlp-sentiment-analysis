import pandas as pd

# Load processed review file
df = pd.read_csv("data/processed/translated_cleaned_reviews.csv")

# Keep only rows where cleaned review exists
df = df.dropna(subset=["cleaned_review"]).copy()

# Create sentiment label from review score
def get_sentiment(score):
    if score in [1, 2]:
        return "negative"
    elif score == 3:
        return "neutral"
    else:
        return "positive"

df["sentiment"] = df["review_score"].apply(get_sentiment)

# Keep only columns needed for modeling
model_df = df[[
    "review_id",
    "order_id",
    "review_score",
    "translated_review",
    "cleaned_review",
    "sentiment"
]].copy()

# Save prepared file
model_df.to_csv("data/processed/model_ready_reviews.csv", index=False)

print("Saved model data to data/processed/model_ready_reviews.csv")
print("\nSentiment distribution:")
print(model_df["sentiment"].value_counts())