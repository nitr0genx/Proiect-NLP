import pandas as pd
import re
import os
from sklearn.model_selection import train_test_split

RAW_DIR       = "data/raw"
PROCESSED_DIR = "data/processed"

LANGUAGE_FILES = {
    "en": "eng_news_2025_30K-sentences.txt",
    "fr": "fra_news_2024_30K-sentences.txt",
    "it": "ita_news_2024_30K-sentences.txt",
    "pt": "por_news_2024_30K-sentences.txt",
    "ro": "ron_news_2024_30K-sentences.txt",
    "es": "spa_news_2024_30K-sentences.txt",
    "ro-en": "romgleza-sentences.txt"
}

MAX_CHARS = 300

# curatare text
def clean_text(text):
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)           # spatii multiple -> unul
    text = re.sub(r'^\d+(\.\s+|\s+)', '', text)      # elimin numarul de linie dacă a ramas
    return text

def is_valid(text):
    if len(text.split()) < 3: # filtrez sa nu am enunturi prea scurte
        return False
    if not (len(text) <= MAX_CHARS): # filtrez sa nu am enunturi prea lungi
        return False
    if re.search(r'http\S+', text):            # elimin linii cu URL-uri
        return False
    if text.count('|') > 3:                    # elimin linii de tip tabel
        return False
    return True

# incarc enunturile
def load_sentences(filepath, lang_code):
    samples = []

    is_rosts = "romgleza-sentences" in filepath.lower()

    with open(filepath, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")

            if len(parts) < 2:
                continue

            text = clean_text(parts[1])
            if is_valid(text):
                samples.append({
                    "text": text,
                    "label": lang_code,
                    "source": "RO-STS_processed" if is_rosts else "leipzig_news"
                })

    print(f"  [{lang_code}] {len(samples):,} valid sentences")

    return samples

# adaug toate limbile
all_samples = []

for lang, filename in LANGUAGE_FILES.items():
    filepath = os.path.join(RAW_DIR, filename)
    if not os.path.exists(filepath):
        print(f"Missing file: {filepath}")
        continue
    samples = load_sentences(filepath, lang)
    all_samples.extend(samples)

df = pd.DataFrame(all_samples)

TARGET_SIZE = df[df["label"] == "ro-en"].shape[0]

# balansez datele
print(f"\nBalancing all classes to {TARGET_SIZE:,} samples...")

balanced_df = []

for label in df["label"].unique():
    subset = df[df["label"] == label]
    sampled = subset.sample(n=TARGET_SIZE, random_state=42)
    balanced_df.append(sampled)

df = pd.concat(balanced_df).reset_index(drop=True)

print("\nNew distribution:")
print(df["label"].value_counts())

print(f"\nTotal before deduplication: {len(df):,}")
df = df.drop_duplicates(subset=["text"])
print(f"Total after deduplication:       {len(df):,}")

print("\nDistribution per language:")
print(df["label"].value_counts())

# split train / dev / test
# propozitiile sunt independente intre ele deci putem face split direct pe randuri, stratificat per limba

train_df, temp_df = train_test_split(
    df, test_size=0.30,
    stratify=df["label"],
    random_state=42
)
dev_df, test_df = train_test_split(
    temp_df, test_size=0.50,
    stratify=temp_df["label"],
    random_state=42
)

os.makedirs(PROCESSED_DIR, exist_ok=True)

train_df.to_csv(os.path.join(PROCESSED_DIR, "train.csv"), index=False)
dev_df.to_csv(os.path.join(PROCESSED_DIR, "dev.csv"),     index=False)
test_df.to_csv(os.path.join(PROCESSED_DIR, "test.csv"),   index=False)

print(f"\nDataset saved in {PROCESSED_DIR}/")
print(f"   train.csv  ->  {len(train_df):,} rows")
print(f"   dev.csv    ->  {len(dev_df):,} rows")
print(f"   test.csv   ->  {len(test_df):,} rows")