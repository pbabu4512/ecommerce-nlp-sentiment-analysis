import pandas as pd
import joblib

# Load trained model
model = joblib.load("outputs/sentiment_model.pkl")

# Load prepared review data
df = pd.read_csv("data/processed/model_ready_reviews.csv")

# Keep only rows with cleaned text
df = df.dropna(subset=["cleaned_review"]).copy()

# Predict sentiment
df["predicted_sentiment"] = model.predict(df["cleaned_review"])

# Save output
df.to_csv("data/processed/reviews_with_predicted_sentiment.csv", index=False)

print("Saved predictions to data/processed/reviews_with_predicted_sentiment.csv")
print("\nPredicted sentiment counts:")
print(df["predicted_sentiment"].value_counts())