from typing import List, Literal
from collections.abc import Iterator
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from tokenizers.processors import TemplateProcessing
import pandas as pd

CHUNK_SIZE = 10000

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

def train_tokenizer(lang: Literal["en", "es"]):
    tokenizer = Tokenizer(WordLevel(unk_token="<UNK>"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = WordLevelTrainer(special_tokens=["<UNK>", "<PAD>", "<SOS>", "<EOS>"], vocab_size=50000)
    tokenizer.train_from_iterator(load_docs(lang), trainer)

    tokenizer.post_processor = TemplateProcessing(
         special_tokens=[
              ("<SOS>", tokenizer.token_to_id("<SOS>")),
              ("<EOS>", tokenizer.token_to_id("<EOS>"))
	    ],
         single="<SOS> $A <EOS>"
    )
	
    tokenizer.save(f"data/vocab_{lang}.json")

if __name__ == '__main__':
	train_tokenizer("en")
	train_tokenizer("es")