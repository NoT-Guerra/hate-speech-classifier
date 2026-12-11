"""Tweet normalization.

Kept deliberately light: TF-IDF with character n-grams is robust to spelling
variants, so heavy stemming tends to hurt. We only remove noise that carries no
signal (URLs, user handles, retweet markers, HTML entities) and normalize case,
elongated letters and whitespace.
"""

from __future__ import annotations

import html
import re

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
RT_RE = re.compile(r"\bRT\b:?", re.IGNORECASE)
HASHTAG_RE = re.compile(r"#(\w+)")
ELONGATED_RE = re.compile(r"(\S)\1{2,}")  # "soooo" -> "soo", "!!!!" -> "!!"
NON_TEXT_RE = re.compile(r"[^a-z0-9'!?\s]")
SPACES_RE = re.compile(r"\s+")


def clean_tweet(text: str) -> str:
    text = html.unescape(text)
    text = URL_RE.sub(" URL ", text)
    text = MENTION_RE.sub(" USER ", text)
    text = RT_RE.sub(" ", text)
    text = HASHTAG_RE.sub(r"\1", text)  # keep the word, drop the '#'
    text = text.lower()
    text = ELONGATED_RE.sub(r"\1\1", text)
    text = NON_TEXT_RE.sub(" ", text)
    return SPACES_RE.sub(" ", text).strip()
