from datasets import load_dataset
import pandas as pd

# Download IMDb dataset
dataset = load_dataset("stanfordnlp/imdb")

# Take a smaller sample for training
train_data = dataset["train"].shuffle(seed=42).select(range(5000))

# Convert into DataFrame
df = pd.DataFrame(train_data)

# Convert numerical labels into text
df["sentiment"] = df["label"].map({
    0: "negative",
    1: "positive"
})

# Save dataset
df[["text", "sentiment"]].to_csv(
    "dataset/reviews.csv",
    index=False
)

print("Dataset downloaded successfully!")
print(df[["text", "sentiment"]].head())
