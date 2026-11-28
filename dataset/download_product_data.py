
from huggingface_hub import hf_hub_download
from pathlib import Path
import pandas as pd
import shutil

# Create dataset folder if necessary
output_dir = Path("dataset")
output_dir.mkdir(exist_ok=True)

# Download training and testing files
for filename in ["train.csv", "test.csv"]:

    print(f"\nDownloading {filename}...")

    downloaded_path = hf_hub_download(
        repo_id="Cleanlab/amazon-reviews",
        filename=filename,
        repo_type="dataset"
    )

    # Copy into our project
    destination = output_dir / f"product_{filename}"
    shutil.copy2(downloaded_path, destination)

    # Read and inspect the data
    df = pd.read_csv(destination)

    print(f"{filename} downloaded successfully!")
    print("Number of reviews:", len(df))
    print("Columns:", df.columns.tolist())

    print("\nSample reviews:")
    print(df.head(3).to_string(index=False))

    print("\nSentiment labels:")
    print(df["label"].value_counts())
    
print("\nProduct dataset preparation completed!")
