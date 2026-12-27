"""Download the TinyStories validation split as the teaching corpus.

    python data/prepare_tinystories.py

Writes data/tinystories_valid.txt (about 22.5 MB, ~4.5M GPT-2 tokens).
The file is not committed; the script is the source of truth.
"""

import os
import urllib.request

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
OUT = os.path.join(os.path.dirname(__file__), "tinystories_valid.txt")


def main():
    if os.path.exists(OUT):
        print(f"{OUT} already exists ({os.path.getsize(OUT):,} bytes)")
        return
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, OUT)
    print(f"wrote {OUT} ({os.path.getsize(OUT):,} bytes)")


if __name__ == "__main__":
    main()
