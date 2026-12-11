from hate_speech.preprocess import clean_tweet


def test_removes_noise():
    raw = "RT @someone: Sooooo happy!!! &amp; more http://t.co/abc #Music"
    assert clean_tweet(raw) == "user soo happy!! more url music"


def test_idempotent_and_lowercase():
    once = clean_tweet("Hello   WORLD  www.example.com")
    assert once == "hello world url"
    assert clean_tweet(once) == once


def test_empty():
    assert clean_tweet("") == ""
