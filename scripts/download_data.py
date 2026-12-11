"""Download the public dataset into data/ (not committed to git)."""

from hate_speech.data import download

if __name__ == "__main__":
    print(f"Dataset available at {download()}")
