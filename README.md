# BaitCheck AI
SMS fraud (smishing) detector. Check a suspicious message before you click.

**Live app:** https://baitcheck.streamlit.app/

## Features
- Classifies an English SMS as legitimate or fraudulent
- Shows a risk level
- Highlights warning words and links

## Pipeline
TF-IDF (with custom text cleaning) and a classifier in one scikit-learn `Pipeline`. `GridSearchCV` with grouped, stratified cross-validation tunes four models. The best is chosen by CV F1 on the training split, then checked on a held-out 25% test split. Results and best parameters are in `models/metrics.json`.

## Data and limitations
SMS Phishing Dataset (Mishra & Soni), https://data.mendeley.com/datasets/f45bkkt8pr . Ham = 0, smishing = 1, spam is excluded.

English only. Scores on this dataset do not show accuracy on new or local (e.g. Pakistani) scams.

## Run locally (Python 3.12)
```
pip install -r requirements.txt
streamlit run app.py
```

To retrain the model (optional):
```
python train_model.py
```