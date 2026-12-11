# Fake Online Review Detection Using Machine Learning and NLP

TF-IDF + Multinomial NB / Logistic Regression / LinearSVC (scikit-learn Pipelines). Best model is picked by validation F1, then scored once on a held-out 20% test set.

## Dataset
Deceptive Opinion Spam Corpus v1.4 (Ott, Choi, Cardie, Hancock, ACL 2011): 1,600 labelled hotel reviews (800 truthful, 800 deceptive) for 20 Chicago hotels.
- Original source: http://myleott.com/op-spam.html
- Copy bundled here: `data/deceptive-opinion.csv`, taken from the GitHub mirror https://github.com/anusuyababy/Deceptive-opinion-spam-corpus-using-machine-learning-models (`deceptive.csv`). Columns: `deceptive, hotel, polarity, source, text`.
- Manual download: get the corpus from the original source, convert to a CSV with `deceptive` (truthful/deceptive) and `text` columns, and run `python train.py path/to/file.csv`.

## IEEE base reference
**PENDING.** No IEEE conference paper could be verified within the one-minute research limit, and none is invented here. Add the verified title, DOI and IEEE Xplore link before submission.

## Run
```
pip install -r requirements.txt
python train.py            # trains, writes model.joblib and outputs/
streamlit run app.py       # opens the web app
```

## Outputs (`outputs/`)
`class_distribution.png`, `review_length_distribution.png`, `model_comparison.png`, `confusion_matrix.png`, `model_comparison.csv`, `results.json`.

## Limitations
The dataset is small, hotel-only and crowd-sourced (deceptive reviews were written by paid workers), so results will not carry over to real marketplace fake reviews. Predictions do not prove authenticity. No confidence scores are shown because LinearSVC and the pipeline's selected model are not calibrated.

## Research References

### Original Dataset Research Paper

- Title: Finding Deceptive Opinion Spam by Any Stretch of the Imagination
- Authors: Myle Ott, Yejin Choi, Claire Cardie and Jeffrey T. Hancock
- Conference: ACL 2011
- Publisher: Association for Computational Linguistics
- Paper: https://aclanthology.org/P11-1032/
- Dataset: http://myleott.com/op-spam.html

### Relevance to This Project

The project uses the Deceptive Opinion Spam Corpus,
containing 1,600 labelled hotel reviews.

The implementation compares Multinomial Naive Bayes,
Logistic Regression and Linear SVM using TF-IDF
feature extraction.

### Research Status

The original implementation uses the ACL research
dataset. IEEE conference references are to be
verified separately.

