import pandas as pd
import re
import string
import time
from deep_translator import GoogleTranslator
from nltk.corpus import stopwords
from nltk.tokenize import wordpunct_tokenize
from nltk.stem import WordNetLemmatizer

# Load dataset
reviews = pd.read_csv("data/raw/olist_order_reviews_dataset.csv")

# Keep only rows with review text
reviews = reviews.dropna(subset=["review_comment_message"]).copy()

# Start with a small sample first
reviews = reviews.head(500).copy()

# Reset index so row numbers are clean
reviews.reset_index(drop=True, inplace=True)

# Initialize translator
translator = GoogleTranslator(source="auto", target="en")

# Initialize NLP tools
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def safe_translate(text, max_retries=3, sleep_seconds=2):
    """
    Translate text with retry logic.
    Returns translated text if successful, otherwise returns None.
    """
    for attempt in range(max_retries):
        try:
            translated = translator.translate(text)
            return translated
        except Exception as e:
            print(f"Translation failed on attempt {attempt + 1}: {e}")
            time.sleep(sleep_seconds)

    return None


def clean_text(text):
    """
    Clean translated review text for NLP.
    """
    if pd.isna(text):
        return None

    # Convert to lowercase
    text = text.lower()

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Tokenize
    tokens = wordpunct_tokenize(text)

    # Remove stopwords, short words, and lemmatize
    cleaned_tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words and len(word) > 2
    ]

    # Join back to string
    return " ".join(cleaned_tokens)


# Create empty columns first
reviews["translated_review"] = None
reviews["cleaned_review"] = None

# Translate row by row and save progress
for i in range(len(reviews)):
    original_text = reviews.loc[i, "review_comment_message"]

    translated_text = safe_translate(original_text, max_retries=3, sleep_seconds=2)
    reviews.loc[i, "translated_review"] = translated_text

    cleaned_text = clean_text(translated_text)
    reviews.loc[i, "cleaned_review"] = cleaned_text

    # Show progress every 20 rows
    if (i + 1) % 20 == 0:
        print(f"Processed {i + 1} rows")

        # Save intermediate progress
        reviews.to_csv("data/processed/translated_cleaned_reviews_partial.csv", index=False)

    # Small pause between requests to reduce server blocking
    time.sleep(1)

# Save final output
reviews.to_csv("data/processed/translated_cleaned_reviews.csv", index=False)

print("\nProcessing complete.")
print("Saved final file to data/processed/translated_cleaned_reviews.csv")