
import joblib

# Load product review model
model = joblib.load("models/sentiment_model.pkl")

# Sample product reviews
reviews = [
    "The battery backup is excellent and lasts all day.",
    "The camera quality is terrible. Very disappointed.",
    "Amazing product. Worth every penny.",
    "The product stopped working after two days.",
    "Good quality and fast delivery.",
    "Poor packaging and damaged product."
]

# Predict sentiment
predictions = model.predict(reviews)

# Display results
print("\n===== ReviewSense AI =====")

for review, sentiment in zip(reviews, predictions):

    print("\nReview:", review)
    print("Sentiment:", sentiment.upper())
