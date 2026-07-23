from typing import Literal
from tokenizers import Tokenizer
import torch
import torch.nn as nn
import fasttext
import fasttext.util
import argparse
import tqdm
import numpy as np

EMB_DIM = 300

def embedding_matrix_from_words(lang: Literal["en", "es"]) -> nn.Embedding:
	if lang not in ["en", "es"]:
		raise ValueError(f"Expected lang to be 'en' or 'es', got : {lang}")

	fasttext.util.download_model(lang, if_exists="ignore")

	tokenizer_file = f"data/vocab_{lang}.json"
	word_embeddings_file = f"cc.{lang}.300.bin"

	tokeniner = Tokenizer.from_file(tokenizer_file)
	vocab = tokeniner.get_vocab()
	vocab_size = tokeniner.get_vocab_size()
	words = list(vocab.keys())

	word_embeddings = fasttext.load_model(word_embeddings_file)

	emb = np.zeros((vocab_size, EMB_DIM), dtype=np.float32)

	with torch.no_grad():
		for w in tqdm.tqdm(words, desc=f"building matrix for lang = {lang}"):
			v = word_embeddings.get_word_vector(w)
			index = vocab.get(w)
			emb[index] = v

	return nn.Embedding.from_pretrained(torch.from_numpy(emb))

if __name__ == "__main__":
	parser = argparse.ArgumentParser(
		prog="make_embedding",
        description="Build Embedding matrices from FastText vectors",
    )

	parser.add_argument("-l", "--lang", type=str, required=True, help="Target language to create embedding matrix from")

	args = parser.parse_args()

	emb = embedding_matrix_from_words(args.lang)

	torch.save(emb.state_dict(), f"data/embedding_{args.lang}.pth")