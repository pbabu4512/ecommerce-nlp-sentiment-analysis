import pandas as pd

# Load business ready table
df = pd.read_csv("data/processed/business_ready_reviews.csv")

# Keep rows with required values
df = df.dropna(subset=["predicted_sentiment", "delivery_delay_days"]).copy()

# Average delivery delay by sentiment
result = (
    df.groupby("predicted_sentiment")["delivery_delay_days"]
    .mean()
    .reset_index()
    .sort_values("delivery_delay_days", ascending=False)
)

print("\nAverage delivery delay by sentiment:\n")
print(result)

# Save result
result.to_csv("outputs/delivery_delay_by_sentiment.csv", index=False)

print("\nSaved to outputs/delivery_delay_by_sentiment.csv")