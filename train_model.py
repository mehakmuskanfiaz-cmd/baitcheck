import json, joblib, pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, cross_val_predict
from preprocessing import clean_text
from evaluation import evaluate
from dataset.seed import rows

ROOT = Path(__file__).parent

def load_data():
    # Real data (columns LABEL, TEXT, tab-separated). Generic spam is excluded: spam is not proof of fraud.
    frames, sources = [], []
    for f in sorted((ROOT / "dataset").glob("*.csv")):
        raw = pd.read_csv(f, sep="\t", encoding="utf-8", encoding_errors="replace")
        raw.columns = raw.columns.str.upper()
        raw["label"] = raw["LABEL"].str.strip().str.lower().map({"ham": 0, "smishing": 1})
        raw = raw.dropna(subset=["label", "TEXT"]).rename(columns={"TEXT": "text"})
        raw["group"] = raw.text.map(clean_text)
        frames.append(raw[["text", "label", "group"]]); sources.append(f.name)
    if not frames:  # synthetic messages are only a fallback when no real data is present
        frames, sources = [pd.DataFrame(rows(), columns=["text", "label", "group"])], ["synthetic seed"]
    df = pd.concat(frames); df["label"] = df.label.astype(int)
    df["clean"] = df.text.map(clean_text)
    df = df[df.clean != ""]
    df = df[df.groupby("clean").label.transform("nunique") == 1]  # drop conflicting labels
    return df.drop_duplicates("clean").reset_index(drop=True), sources

def main():
    df, sources = load_data()
    X, y, g = df.text, df.label, df.group
    tr, te = next(StratifiedGroupKFold(4, shuffle=True, random_state=42).split(X, y, g))
    cv = list(StratifiedGroupKFold(4, shuffle=True, random_state=7).split(X.iloc[tr], y.iloc[tr], g.iloc[tr]))
    models = {"Logistic Regression": LogisticRegression(C=5, class_weight="balanced", max_iter=2000),
              "Multinomial Naive Bayes": MultinomialNB(alpha=0.3),
              "Random Forest": RandomForestClassifier(200, class_weight="balanced", random_state=42),
              "Linear SVM": CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=3)}
    grids = {"Logistic Regression": {"clf__C": [0.5, 5, 20]},
             "Multinomial Naive Bayes": {"clf__alpha": [0.05, 0.3, 1.0]},
             "Random Forest": {"clf__min_samples_leaf": [1, 3]},
             "Linear SVM": {"clf__estimator__C": [0.1, 1, 5]}}
    results, pipes = {}, {}
    for name, m in models.items():
        pipe = Pipeline([("tfidf", TfidfVectorizer(preprocessor=clean_text, sublinear_tf=True)), ("clf", m)])
        grid = {"tfidf__ngram_range": [(1, 1), (1, 2)], **grids[name]}
        search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1).fit(X.iloc[tr], y.iloc[tr])
        pipes[name] = search.best_estimator_
        results[name] = {"best_params": search.best_params_,
                         "cv": evaluate(y.iloc[tr], cross_val_predict(pipes[name], X.iloc[tr], y.iloc[tr], cv=cv))}
    best = max(results, key=lambda n: results[n]["cv"]["f1"])  # chosen without looking at test data
    for name, p in pipes.items():
        results[name]["test"] = evaluate(y.iloc[te], p.predict(X.iloc[te]))
    joblib.dump(pipes[best], ROOT / "models/pipeline.joblib", compress=3)
    eda = {"messages": len(df), "legitimate": int((y == 0).sum()), "fraudulent": int(y.sum()),
           "mean_length": df.text.str.len().groupby(y).mean().round(1).to_dict(), "train": len(tr), "test": len(te)}
    (ROOT / "models/metrics.json").write_text(json.dumps(dict(best=best, sources=sources, eda=eda, results=results), indent=1))
    print(best, eda)
    for n, r in results.items():
        print(n, r["best_params"])
        for split in ("cv", "test"):
            print("  ", split, {k: round(float(v), 3) for k, v in r[split].items() if k != "confusion_matrix"}, r[split]["confusion_matrix"])

if __name__ == "__main__":
    main()
