# hate-speech-classifier

[![CI](https://github.com/NoT-Guerra/hate-speech-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/NoT-Guerra/hate-speech-classifier/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20linear%20models-orange)

Classification of tweets into **hate speech**, **offensive language** or **neither**, with
TF-IDF features and linear models.

> **About this project.** This is a reconstruction of the team project I worked on during the
> **Maggioli Bootcamp 2022**. The original code was not kept, so the pipeline has been rebuilt
> from scratch on a **public dataset** (below). The original work was done as a team.

> ⚠️ The dataset contains offensive and hateful language.

## Dataset

[Davidson et al. (2017)](https://github.com/t-davidson/hate-speech-and-offensive-language),
*Automated Hate Speech Detection and the Problem of Offensive Language*, ICWSM 2017 (MIT
license). 24,783 English tweets labelled by crowd workers:

| Class | Tweets | Share |
|---|---:|---:|
| offensive | 19,190 | 77.4% |
| neither | 4,163 | 16.8% |
| hate_speech | 1,430 | 5.8% |

The dataset is **not** committed: it is downloaded on first use into `data/`.

## Approach

1. **Preprocessing** (`preprocess.py`): unescape HTML, replace URLs and @mentions with
   placeholders, drop `RT`, keep hashtag words, lowercase, squeeze elongated letters.
2. **Features**: word 1–2-grams + character 2–5-grams (TF-IDF, sublinear TF). Character
   n-grams make the model robust to misspellings and obfuscated words.
3. **Models**: Complement Naive Bayes, Logistic Regression and Linear SVM, the linear ones with
   `class_weight="balanced"` to handle the 6% minority class.
4. **Evaluation**: stratified 80/20 split, **macro F1** and **hate-speech F1** (accuracy is
   misleading here: always answering *offensive* scores 77%).

## Results

Test set of 4,957 tweets:

| Model | Macro F1 | Hate speech F1 |
|---|---:|---:|
| **Linear SVM** | **0.751** | **0.445** |
| Logistic Regression | 0.740 | 0.439 |
| Complement NB | 0.665 | 0.300 |

Best model (Linear SVM), per class:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| hate_speech | 0.478 | 0.416 | 0.445 |
| offensive | 0.951 | 0.931 | 0.941 |
| neither | 0.815 | 0.928 | 0.868 |

**Takeaways.** Separating offensive language from neutral text is easy; separating *hate
speech* from *offensive* language is not. Most hate-speech errors are predicted as
offensive, because the two share vocabulary and the difference often lies in the target (a
group rather than an individual). This is consistent with the original paper. The labels
reflect 2017 US Twitter and crowd-worker judgement, so the model does not transfer well to
other domains: it is a baseline, not a moderation tool.

The full analysis (EDA, preprocessing examples, confusion matrix, discussion) is in
[`notebooks/hate_speech_classification.ipynb`](notebooks/hate_speech_classification.ipynb).

## Usage

```bash
pip install -e .
hate-speech train                 # downloads data, compares models, saves the best one
hate-speech predict "some text" "another sentence"
```

`train` writes `models/best_model.joblib` and `models/best_model.metrics.json`.

To run the notebook:

```bash
pip install -e ".[notebook]"
jupyter notebook notebooks/hate_speech_classification.ipynb
```

## Project structure

```
src/hate_speech/
├── data.py         # download + load the public dataset
├── preprocess.py   # tweet normalization
├── model.py        # feature pipeline, candidate models, evaluation
└── cli.py          # `hate-speech train | predict`
notebooks/          # analysis notebook
tests/              # pytest (synthetic, neutral examples only)
```

## Possible improvements

- Fine-tune a transformer pre-trained on tweets (e.g. BERTweet) and compare with this baseline.
- Tune the decision threshold of the hate class to trade precision for recall.
- Evaluate on a second dataset to measure cross-domain robustness.

## License

Code: [MIT](LICENSE). Dataset: MIT, © 2017 Thomas Davidson.
