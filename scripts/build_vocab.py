from typing import List, Literal
from collections.abc import Iterator
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from tokenizers.processors import TemplateProcessing
import pandas as pd
import argparse
import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

CHUNK_SIZE = 10000
CONFIG_FILE = os.environ.get("CONFIG_FILE")

LANG_BY_SENTENCE_TYPE = {"src": "en", "target": "es"}

def load_docs_v2(lang: Literal["en", "es"]) -> Iterator[List[str]]:
    if lang == "en":
        filename = "src.txt"
    elif lang == "es":
        filename = "target.txt"
    else:
        raise ValueError(f"lang should be 'en' or 'es', but got : {lang}")

    for split in ["train", "test", "validation"]:
        with open(f"data/{split}/{filename}", "r", encoding="utf-8") as f:
            lines = f.read().splitlines()

        lines = [line for line in lines if line.strip()]

        for i in range(0, len(lines), CHUNK_SIZE):
            yield lines[i:i + CHUNK_SIZE]

def load_docs(lang: Literal["en", "es"]) -> Iterator[List[str]]:
    for split in ["train", "test", "validation"]:
        for chunk in pd.read_csv(f"data/{split}.csv", chunksize=CHUNK_SIZE):
            docs = []

            chunk = chunk.dropna(subset=["english", "spanish"])

            if lang == "en":
                 docs = chunk["english"].tolist()
            elif lang == "es":
                 docs = chunk["spanish"].tolist()
            else:
                 raise ValueError(f"lang should be 'en' or 'es', but got : {lang}")

            yield docs

def train_tokenizer(lang: Literal["en", "es"], vocab_size: int, save_path: str):
    tokenizer = Tokenizer(WordLevel(unk_token="<UNK>"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = WordLevelTrainer(special_tokens=["<UNK>", "<PAD>", "<SOS>", "<EOS>"], vocab_size=vocab_size)
    tokenizer.train_from_iterator(load_docs_v2(lang), trainer)

    tokenizer.post_processor = TemplateProcessing(
        special_tokens=[
            ("<SOS>", tokenizer.token_to_id("<SOS>")),
            ("<EOS>", tokenizer.token_to_id("<EOS>"))
        ],
        single="<SOS> $A <EOS>"
    )

    tokenizer.save(save_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog="build_vocab",
        description="Build WordLevel tokenizers from training data",
    )
    parser.add_argument(
        "-f", "--force",
        action="store_true",
        help="Rebuild vocab even if present and override."
    )
    args = parser.parse_args()

    with open(CONFIG_FILE, "r") as f:
        config = yaml.safe_load(f)

    model_config = config.get("model")
    if not model_config:
        raise RuntimeError(f"no model config provided in {CONFIG_FILE}")

    vocab_config = model_config.get("vocab")
    if not vocab_config:
        raise RuntimeError(f"no vocab config provided in {CONFIG_FILE}")

    for sentence_type, lang in LANG_BY_SENTENCE_TYPE.items():
        entry = vocab_config.get(sentence_type)
        if not entry:
            raise RuntimeError(f"no vocab.{sentence_type} config provided in {CONFIG_FILE}")

        path = entry.get("path")
        size = entry.get("vocab_size")

        if not args.force and Path(path).is_file():
            print(f"Skipping build for vocab.{sentence_type} ({lang}), found existing vocab at {path}")
            continue

        print(f"building vocab.{sentence_type} ({lang}) -> {path} (size={size})")
        train_tokenizer(lang, size, path)
