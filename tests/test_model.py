import pandas as pd
import pytest

from hate_speech import data
from hate_speech.model import candidate_models, train_and_compare

# Tiny, synthetic and neutral corpus: we only test that the pipeline wires up correctly.
TRAIN = {
    "hate_speech": [
        "group x must leave our country now",
        "we should get rid of group x people",
        "group x are not welcome here leave",
        "kick group x out of the country",
    ],
    "offensive": [
        "you are a stupid clown",
        "shut up you stupid fool",
        "what a dumb clown",
        "stupid fool cannot even play",
    ],
    "neither": [
        "lovely weather in cesena today",
        "the race starts at three pm",
        "great lap time in qualifying",
        "coffee with friends this morning",
    ],
}


def corpus():
    texts, labels = [], []
    for label, items in TRAIN.items():
        for t in items * 3:
            texts.append(t)
            labels.append(label)
    return pd.Series(texts), pd.Series(labels)


def test_all_candidates_train_and_predict():
    x, y = corpus()
    results, fitted = train_and_compare(x, y, x, y)
    assert {r.name for r in results} == set(candidate_models())
    assert results[0].macro_f1 >= results[-1].macro_f1
    assert results[0].confusion.shape == (3, 3)
    pred = fitted[results[0].name].predict(["great weather for the race today"])
    assert pred[0] == "neither"


def test_load_maps_labels(tmp_path):
    csv = tmp_path / "d.csv"
    csv.write_text(
        ",count,hate_speech,offensive_language,neither,class,tweet\n"
        "0,3,3,0,0,0,a\n1,3,0,3,0,1,b\n2,3,0,0,3,2,c\n"
    )
    df = data.load(csv)
    assert df["label"].tolist() == ["hate_speech", "offensive", "neither"]


def test_load_rejects_bad_file(tmp_path):
    csv = tmp_path / "d.csv"
    csv.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        data.load(csv)
