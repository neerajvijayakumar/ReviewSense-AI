
import pandas as pd
import joblib
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load product training dataset
train_df = pd.read_csv("dataset/product_train.csv")

# 2. Load separate testing dataset
test_df = pd.read_csv("dataset/product_test.csv")

# 3. Remove empty reviews
train_df = train_df.dropna(subset=["review_text", "label"])
test_df = test_df.dropna(subset=["review_text", "label"])

# 4. Prepare training data
X_train = train_df["review_text"].astype(str)
y_train = train_df["label"].str.lower().str.strip()

# 5. Prepare testing data
X_test = test_df["review_text"].astype(str)
y_test = test_df["label"].str.lower().str.strip()

print("Training reviews:", len(X_train))
print("Testing reviews:", len(X_test))

# 6. Create ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=10000
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

# 7. Train model
print("\nTraining product review model...")
model.fit(X_train, y_train)

# 8. Predict test reviews
y_pred = model.predict(X_test)

# 9. Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nTraining completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 10. Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/sentiment_model.pkl")

print("\nProduct sentiment model saved successfully!")
