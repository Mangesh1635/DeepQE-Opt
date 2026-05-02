import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.optim as optim

from model import BiLSTMModel
from quality_estimator import build_quality_feature, get_embeddings

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.csv"
FEEDBACK_PATH = BASE_DIR / "feedback.csv"

CURATED_EXAMPLES = [
    {
        "source": "I missed my train",
        "translation": "माझी ट्रेन चुकली",
        "language": "mr",
        "score": 0.98,
    },
    {
        "source": "I missed my train",
        "translation": "मी माझा ट्रेन गमावला",
        "language": "mr",
        "score": 0.35,
    },
    {
        "source": "I lost my train",
        "translation": "मी माझी ट्रेन हरवली",
        "language": "mr",
        "score": 0.95,
    },
    {
        "source": "I lost my train",
        "translation": "माझी ट्रेन चुकली",
        "language": "mr",
        "score": 0.45,
    },
    {
        "source": "I missed my train",
        "translation": "मेरी ट्रेन छूट गई",
        "language": "hi",
        "score": 0.98,
    },
    {
        "source": "I lost my train",
        "translation": "मैंने अपनी ट्रेन खो दी",
        "language": "hi",
        "score": 0.92,
    },
]

def feedback_score(rating):
    rating = str(rating).lower()
    if rating == "good":
        return 0.95
    if rating == "bad":
        return 0.25
    return 0.5

def load_training_rows(language):
    df = pd.read_csv(DATA_PATH)
    if "language" not in df.columns:
        df["language"] = "hi"

    curated_df = pd.DataFrame(CURATED_EXAMPLES)
    df = pd.concat([df, curated_df], ignore_index=True)

    if FEEDBACK_PATH.exists():
        feedback_df = pd.read_csv(FEEDBACK_PATH).fillna("")
        feedback_rows = []

        for _, row in feedback_df.iterrows():
            source = row["source"]
            lang = row["language"]
            corrected_translation = row["corrected_translation"]
            optimized_translation = row["optimized_translation"]

            if row["rating"] == "good" and optimized_translation:
                feedback_rows.append([source, optimized_translation, lang, 0.95])

            if row["rating"] == "bad" and optimized_translation:
                feedback_rows.append([source, optimized_translation, lang, feedback_score(row["rating"])])

            if corrected_translation:
                feedback_rows.append([source, corrected_translation, lang, 0.98])

        if feedback_rows:
            feedback_training_df = pd.DataFrame(
                feedback_rows,
                columns=["source", "translation", "language", "score"],
            )
            df = pd.concat([df, feedback_training_df], ignore_index=True)

    if language != "all":
        df = df[df["language"] == language]

    return df.dropna(subset=["source", "translation", "score"]).reset_index(drop=True)

def build_training_tensors(df):
    features = []
    labels = []

    print("Generating rich embeddings...")
    for _, row in df.iterrows():
        emb1, emb2 = get_embeddings(row["source"], row["translation"])
        features.append(build_quality_feature(emb1, emb2))
        labels.append(float(row["score"]))

    X = torch.tensor(features, dtype=torch.float32).unsqueeze(1)
    y = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

    perm = torch.randperm(X.size(0))
    return X[perm], y[perm]

def train(language, epochs):
    print("Loading dataset...")
    df = load_training_rows(language)
    X, y = build_training_tensors(df)

    print(f"Training v2 model for language={language} on {len(df)} rows...")
    model = BiLSTMModel(input_size=1536)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.MSELoss()
    losses = []

    for epoch in range(epochs):
        optimizer.zero_grad()

        outputs = model(X)
        loss = criterion(outputs, y)

        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        print(f"Epoch {epoch + 1}: Loss = {loss.item()}")

    suffix = "" if language == "all" else f"_{language}"
    model_path = BASE_DIR / f"bilstm_model_v2{suffix}.pth"
    loss_path = BASE_DIR / f"loss_v2{suffix}.png"

    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Training Loss Graph v2 ({language})")
    plt.savefig(loss_path)

    torch.save(model.state_dict(), model_path)
    print(f"Training completed and model saved to {model_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", choices=["all", "hi", "mr"], default="all")
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()
    train(args.language, args.epochs)

if __name__ == "__main__":
    main()
