"""Dataset loading.

Uses the public dataset by Davidson et al. (2017), "Automated Hate Speech
Detection and the Problem of Offensive Language" (ICWSM), released under the
MIT license: ~24.8k tweets annotated by CrowdFlower workers as hate speech,
offensive language or neither.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

from . import LABELS

DATA_URL = (
    "https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/"
    "master/data/labeled_data.csv"
)
DEFAULT_PATH = Path("data/labeled_data.csv")


def download(path: Path = DEFAULT_PATH, url: str = DATA_URL) -> Path:
    """Download the dataset if it is not already present."""
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)  # noqa: S310 (fixed https URL)
    tmp.replace(path)
    return path


def load(path: Path = DEFAULT_PATH) -> pd.DataFrame:
    """Return a DataFrame with columns ``text`` and ``label`` (string label)."""
    df = pd.read_csv(path)
    missing = {"tweet", "class"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    labels = df["class"].map(dict(enumerate(LABELS)))
    out = pd.DataFrame({"text": df["tweet"].astype(str), "label": labels})
    if out["label"].isna().any():
        raise ValueError("Unexpected class ids in dataset")
    return out
