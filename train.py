"""Fake review detection: preprocessing, training, evaluation. Run: python train.py [path/to/csv]"""
import json, re, sys
from pathlib import Path
import joblib, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42
ROOT = Path(__file__).parent
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "deceptive-opinion.csv"
LABELS = {0: "Genuine (truthful)", 1: "Fake (deceptive)"}

# 1. Load + clean (label: 1 = fake/deceptive, 0 = genuine/truthful)
df = pd.read_csv(DATA)
df = df.rename(columns={"deceptive": "label"})[["label", "text"]]
n_raw = len(df)
df = df.dropna(subset=["label", "text"])
df["text"] = df["text"].astype(str).str.replace(r"<[^>]+>", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
df = df[df["text"].str.len() > 0].drop_duplicates(subset="text")
df["label"] = df["label"].str.lower().map({"truthful": 0, "deceptive": 1})
df = df.dropna(subset=["label"]).astype({"label": int}).reset_index(drop=True)
print(f"Loaded {n_raw} rows -> {len(df)} after removing missing/duplicates")

# 2. EDA plots
df["length"] = df["text"].str.split().str.len()
sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(5, 4))
sns.countplot(x=df["label"].map(LABELS), ax=ax, hue=df["label"].map(LABELS), legend=False)
ax.set(title="Fake vs Genuine Review Distribution", xlabel="", ylabel="Reviews"); fig.tight_layout()
fig.savefig(OUT / "class_distribution.png", dpi=150); plt.close(fig)
fig, ax = plt.subplots(figsize=(7, 4))
sns.histplot(data=df.assign(Class=df["label"].map(LABELS)), x="length", hue="Class", bins=40, kde=True, ax=ax)
ax.set(title="Review Length Distribution", xlabel="Words per review"); fig.tight_layout()
fig.savefig(OUT / "review_length_distribution.png", dpi=150); plt.close(fig)

# 3. Split: 80/20 stratified test; validation carved from train for model selection
X_tr, X_te, y_tr, y_te = train_test_split(df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=SEED)
X_sub, X_val, y_sub, y_val = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=SEED)

def make(clf):  # lowercasing, English stop words, alphabetic tokens only, max 5000 features
    return Pipeline([("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b",
                                               max_features=5000, ngram_range=(1, 2), sublinear_tf=True)), ("clf", clf)])
models = {"Multinomial NB": MultinomialNB(), "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
          "Linear SVM": LinearSVC(random_state=SEED)}

def metrics(y, p):
    return {"accuracy": accuracy_score(y, p), "precision": precision_score(y, p), "recall": recall_score(y, p), "f1": f1_score(y, p)}

rows, val_f1 = [], {}
for name, clf in models.items():
    val_f1[name] = f1_score(y_val, make(clf).fit(X_sub, y_sub).predict(X_val))   # selection on validation only
    m = metrics(y_te, make(clf).fit(X_tr, y_tr).predict(X_te))                    # test metrics for comparison
    rows.append({"model": name, "val_f1": val_f1[name], **m})
res = pd.DataFrame(rows).round(4)
res.to_csv(OUT / "model_comparison.csv", index=False); print(res.to_string(index=False))

best = max(val_f1, key=val_f1.get)
final = make(models[best]).fit(X_tr, y_tr)   # refit on full training set; test set untouched until now
pred = final.predict(X_te)
final_m = {k: round(v, 4) for k, v in metrics(y_te, pred).items()}
print(f"Best model by validation F1: {best} | held-out test: {final_m}")
joblib.dump(final, ROOT / "model.joblib")
json.dump({"best_model": best, "selection_metric": "validation F1", "test_metrics": final_m, "n_reviews": len(df),
           "n_train": len(X_tr), "n_test": len(X_te), "comparison": res.to_dict("records"), "label_map": {"0": "Likely Genuine", "1": "Potentially Fake"}},
          open(OUT / "results.json", "w"), indent=2)

# 4. Comparison + confusion matrix plots
fig, ax = plt.subplots(figsize=(8, 4.5))
res.melt(id_vars="model", value_vars=["accuracy", "precision", "recall", "f1"]).pipe(
    lambda d: sns.barplot(data=d, x="model", y="value", hue="variable", ax=ax))
ax.set(title="Model Performance (held-out test set)", ylim=(0.5, 1.0), xlabel="", ylabel="Score"); ax.legend(loc="lower right", ncol=2)
fig.tight_layout(); fig.savefig(OUT / "model_comparison.png", dpi=150); plt.close(fig)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_te, pred), annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Genuine", "Fake"], yticklabels=["Genuine", "Fake"])
ax.set(title=f"Confusion Matrix: {best}", xlabel="Predicted", ylabel="Actual"); fig.tight_layout()
fig.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close(fig)
print("Saved model.joblib and outputs/")
