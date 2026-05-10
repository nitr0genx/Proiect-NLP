import os
import unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)

# setare director de rezultate
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# incarcare date
train_df = pd.read_csv("data/processed/train.csv")
dev_df = pd.read_csv("data/processed/dev.csv")
test_df = pd.read_csv("data/processed/test.csv")
external_eval_df = pd.read_csv("data/processed/external_eval.csv")

X_train, y_train = train_df["text"], train_df["label"]
X_dev, y_dev = dev_df["text"], dev_df["label"]
X_test, y_test = test_df["text"], test_df["label"]
X_ext, y_ext = external_eval_df["text"], external_eval_df["label"]

# mai multe configuratii pentru model
CONFIGS = [
    {
        "name": "char_word_3gram",
        "features": FeatureUnion([
            ("char", TfidfVectorizer(
                analyzer="char", ngram_range=(3, 3),
                max_features=50000, sublinear_tf=True, min_df=2
            )),
            ("word", TfidfVectorizer(
                analyzer="word", ngram_range=(1, 2)
            )),
        ]),
    },
    {
        "name": "char_2_5gram",
        "features": FeatureUnion([
            ("char", TfidfVectorizer(
                analyzer="char", ngram_range=(2, 5),
                max_features=50000, sublinear_tf=True, min_df=2
            )),
        ]),
    },
    {
        "name": "char_word_2_5gram",
        "features": FeatureUnion([
            ("char", TfidfVectorizer(
                analyzer="char", ngram_range=(2, 5),
                max_features=50000, sublinear_tf=True, min_df=2
            )),
            ("word", TfidfVectorizer(
                analyzer="word", ngram_range=(1, 2)
            )),
        ]),
    },
    {
        "name": "char_word_2_4gram",
        "features": FeatureUnion([
            ("char", TfidfVectorizer(
                analyzer="char", ngram_range=(2, 4),
                max_features=50000, sublinear_tf=True, min_df=2
            )),
            ("word", TfidfVectorizer(
                analyzer="word", ngram_range=(1, 2)
            )),
        ]),
    },
]

# selectam dupa ro-en F1 deoarece obiectivul principal e detectia code-switching
# salvam si macro F1 pentru comparare

results = []
best_model = None
best_score = 0
best_name  = ""

for config in CONFIGS:
    model = Pipeline([
        ("features",   config["features"]),
        ("classifier", LinearSVC(dual="auto")),
    ])
    model.fit(X_train, y_train)
    y_dev_pred = model.predict(X_dev)

    score_roen = f1_score(y_dev, y_dev_pred, labels=["ro-en"], average="macro")
    score_macro = f1_score(y_dev, y_dev_pred, average="macro")

    print(f"Configuratie: {config['name']} | DEV ro-en F1: {score_roen:.4f} | Dev Macro F1: {score_macro:.4f}")

    results.append({
        "name": config["name"],
        "model": model,
        "roen_f1": score_roen,
        "macro_f1": score_macro,
    })

    if score_roen > best_score:
        best_score = score_roen
        best_model = model
        best_name = config["name"]

print(f"\nCea mai buna configuratie: {best_name} (ro-en F1 = {best_score:.4f})")

# grafic comparatii pe DEV
fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(len(results))
width = 0.35

bars1 = ax.bar(x - width/2, [r["roen_f1"]  for r in results],
               width, label="ro-en F1",  color="steelblue")
bars2 = ax.bar(x + width/2, [r["macro_f1"] for r in results],
               width, label="Macro F1",  color="salmon")

ax.set_xticks(x)
ax.set_xticklabels([r["name"] for r in results], rotation=15, ha="right")
ax.set_ylim(min(r["roen_f1"] for r in results) - 0.005, 1.001)
ax.set_ylabel("F1 Score")
ax.set_title("Comparatie configuratii pe DEV set")
ax.legend()

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0003,
            f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=8)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0003,
            f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "config_comparison_svm.png"), dpi=150)
plt.show()

# evaluare pe test
print("\nEvaluare pe TEST")
y_test_pred = best_model.predict(X_test)

report = classification_report(y_test, y_test_pred, digits=4)
print(report)

with open(os.path.join(RESULTS_DIR, "report_svm.txt"), "w", encoding="utf-8") as f:
    f.write(f"SVM + TF-IDF n-grams\nBest config: {best_name}\n\n")
    f.write(report)

# matrice de confuzie
def plot_confusion(cm, labels, title, filename):
    cm_norm = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_norm, annot=True, fmt=".2f",
                xticklabels=labels, yticklabels=labels,
                cmap="Blues", vmin=0, vmax=1)
    plt.xlabel("Prezis")
    plt.ylabel("Real")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=150)
    plt.show()

labels = sorted(y_test.unique())

plot_confusion(
    confusion_matrix(y_test, y_test_pred, labels=labels),
    labels,
    f"Matrice de confuzie ({best_name})",
    "confusion_matrix_svm.png"
)

# analiza pe text scurt si fara diacritice
print("\nAnaliza text scurt/fara diacritice")

# text scurt
test_df["text_short"] = test_df["text"].str[:50]
y_pred_short = best_model.predict(test_df["text_short"])

print("Text scurt (50 caractere):")
report_short = classification_report(y_test, y_pred_short, digits=4)
print(report_short)

with open(os.path.join(RESULTS_DIR, "report_svm_short.txt"), "w", encoding="utf-8") as f:
    f.write("Text scurt (50 caractere)\n\n")
    f.write(report_short)

plot_confusion(
    confusion_matrix(y_test, y_pred_short, labels=labels),
    labels,
    "Matrice de confuzie text scurt (50 caractere)",
    "confusion_matrix_svm_short.png"
)

# fara diacritice
def remove_diacritics(text):
    return "".join(
        c for c in unicodedata.normalize("NFD", str(text))
        if unicodedata.category(c) != "Mn"
    )

test_df["text_nodiac"] = test_df["text"].apply(remove_diacritics)
y_pred_nodiac = best_model.predict(test_df["text_nodiac"])

print("\nFara diacritice:")
report_nodiac = classification_report(y_test, y_pred_nodiac, digits=4)
print(report_nodiac)

with open(os.path.join(RESULTS_DIR, "report_svm_nodiac.txt"), "w", encoding="utf-8") as f:
    f.write("Fara diacritice\n\n")
    f.write(report_nodiac)

plot_confusion(
    confusion_matrix(y_test, y_pred_nodiac, labels=labels),
    labels,
    "Matrice de confuzie fara diacritice",
    "confusion_matrix_svm_nodiac.png"
)

# tabel comparativ
print("\nTabel comparativ")
print(f"{'Conditie':<25} {'Acuratete':<12} {'Macro F1'}")
print("-" * 50)

for name, preds in [
    ("Text normal",          y_test_pred),
    ("Text scurt (50 caractere)", y_pred_short),
    ("Fara diacritice",      y_pred_nodiac),
]:
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    print(f"  {name:<23} {acc:.4f}       {f1:.4f}")

# demo cu set de propozitii
print("\nDemo")
demo_texts = [
    "Bună ziua, cum vă simțiți astăzi?",
    "Hello, how are you doing today?",
    "Bonjour, comment allez-vous aujourd'hui?",
    "Buongiorno, come stai oggi?",
    "Buenos días, ¿cómo estás hoy?",
    "Bom dia, como você está hoje?",
    "Basically am fost la un interviu.",
]

for text in demo_texts:
    pred   = best_model.predict([text])[0]
    scores = best_model.decision_function([text])[0]
    top3   = sorted(zip(best_model.classes_, scores), key=lambda x: -x[1])[:3]
    print(f"  [{pred}] {text}")
    print(f"    Top 3: {[(c, f'{s:.2f}') for c, s in top3]}")


# evaluare externa
print("\n" + "="*70)
print("EVALUARE EXTERNA")
print("="*70)

print(f"\nExemple externe: {len(external_eval_df)}")

# predictii
y_ext_pred = best_model.predict(X_ext)

# raport complet
print("\nRaport:")
report_ext = classification_report(y_ext, y_ext_pred, digits=4)
print(report_ext)

with open(os.path.join(RESULTS_DIR, "report_svm_external.txt"), "w", encoding="utf-8") as f:
    f.write("External Evaluation (Cross-domain)\n\n")
    f.write(report_ext)

# matrice de confuzie
labels_ext = sorted(external_eval_df["label"].unique())

plot_confusion(
    confusion_matrix(y_ext, y_ext_pred, labels=labels_ext),
    labels_ext,
    "Matrice de confuzie - External Evaluation",
    "confusion_matrix_svm_external.png"
)

# scoruri generale
acc_ext = accuracy_score(y_ext, y_ext_pred)
macro_ext = f1_score(y_ext, y_ext_pred, average="macro")

print("\nScoruri externe:")
print(f"Accuracy:  {acc_ext:.4f}")
print(f"Macro F1:  {macro_ext:.4f}")

# F1 per clasa
print("\nF1 per clasa:")
for label in labels_ext:
    f1_cls = f1_score(
        y_ext,
        y_ext_pred,
        labels=[label],
        average="macro",
        zero_division=0
    )
    print(f"  {label:<10} {f1_cls:.4f}")

# comparatie TEST vs EXTERNAL
acc_test = accuracy_score(y_test, y_test_pred)
macro_test = f1_score(y_test, y_test_pred, average="macro")

comparison_df = pd.DataFrame({
    "Dataset": ["TEST", "EXTERNAL"],
    "Accuracy": [acc_test, acc_ext],
    "Macro F1": [macro_test, macro_ext],
})

print("\nComparatie TEST vs EXTERNAL:")
print(comparison_df)

# grafic comparativ
fig, ax = plt.subplots(figsize=(7, 4))

x = np.arange(len(comparison_df))
width = 0.35

bars1 = ax.bar(
    x - width/2,
    comparison_df["Accuracy"],
    width,
    label="Accuracy"
)

bars2 = ax.bar(
    x + width/2,
    comparison_df["Macro F1"],
    width,
    label="Macro F1"
)

ax.set_xticks(x)
ax.set_xticklabels(comparison_df["Dataset"])
ax.set_ylim(0, 1.02)

ax.set_ylabel("Score")
ax.set_title("TEST vs EXTERNAL - SVM robustness")
ax.legend()

for bars in [bars1, bars2]:
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.01,
            f"{bar.get_height():.3f}",
            ha="center",
            fontsize=8
        )

plt.tight_layout()
plt.savefig(
    os.path.join(RESULTS_DIR, "svm_test_vs_external.png"),
    dpi=150
)
plt.show()

# exemple gresite
errors_df = pd.DataFrame({
    "text": X_ext,
    "real": y_ext,
    "pred": y_ext_pred
})

errors_df = errors_df[errors_df["real"] != errors_df["pred"]]

print(f"\nNumar exemple gresite: {len(errors_df)}")

if len(errors_df) > 0:
    print("\nPrimele 20 exemple gresite:\n")

    for i, row in errors_df.head(20).iterrows():
        print(f"TEXT: {row['text']}")
        print(f"REAL: {row['real']} | PRED: {row['pred']}")
        print("-" * 60)

    errors_df.to_csv(
        os.path.join(RESULTS_DIR, "svm_external_errors.csv"),
        index=False,
        encoding="utf-8"
    )

print("\nEvaluare externa finalizata.")

# input manual
print("\nInput manual (scrie 'exit' pentru a opri)")
while True:
    text = input("Introduceti textul: ").strip()
    if text.lower() == "exit":
        break
    if not text:
        continue

    pred   = best_model.predict([text])[0]
    scores = best_model.decision_function([text])[0]
    top3   = sorted(zip(best_model.classes_, scores), key=lambda x: -x[1])[:3]

    print(f"  Predictie: {pred}")
    print(f"  Top 3: {[(c, f'{s:.2f}') for c, s in top3]}\n")