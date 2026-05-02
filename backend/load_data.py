from datasets import load_dataset
import pandas as pd
import random

print("Loading dataset...")

dataset = load_dataset("cfilt/iitb-english-hindi")

data = dataset['train'].select(range(600))  # increased size

rows = []

def create_noise(translation):
    words = translation.split()

    if len(words) < 3:
        return translation + " गलत"

    # 🔹 Type 1: remove word
    t1 = " ".join(words[:-1])

    # 🔹 Type 2: shuffle words
    t2 = " ".join(random.sample(words, len(words)))

    # 🔹 Type 3: replace verb (simple)
    t3 = translation.replace("है", "था")

    return [t1, t2, t3]

for item in data:
    source = item['translation']['en']
    translation = item['translation']['hi']

    # ✅ correct
    rows.append([source, translation, random.uniform(0.85, 1.0)])

    # ❗ slight errors
    noise_versions = create_noise(translation)

    for noise in noise_versions:
        rows.append([source, noise, random.uniform(0.4, 0.7)])

    # ❌ strong wrong (reverse)
    wrong = translation[::-1]
    rows.append([source, wrong, random.uniform(0.0, 0.3)])

df = pd.DataFrame(rows, columns=["source", "translation", "score"])

df.to_csv("data.csv", index=False)

print("Dataset created successfully!")