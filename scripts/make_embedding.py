from typing import Literal
from tokenizers import Tokenizer
import torch
import torch.nn as nn
import fasttext
import fasttext.util
import argparse
import tqdm
import numpy as np
import os
import glob
import yaml
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

EMB_DIM = 300
CONFIG_FILE = os.environ.get("CONFIG_FILE")

def embedding_matrix_from_words(lang: Literal["en", "es"], vocab_path: str) -> nn.Embedding:
	if lang not in ["en", "es"]:
		raise ValueError(f"Expected lang to be 'en' or 'es', got : {lang}")

	fasttext.util.download_model(lang, if_exists="ignore")

	word_embeddings_file = f"cc.{lang}.300.bin"

	tokeniner = Tokenizer.from_file(vocab_path)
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

def clean_up(lang: Literal["es", "en"]):
	files = glob.glob(f"cc.{lang}.300.bin*")
	for f in files:
		os.remove(f)

if __name__ == "__main__":
	parser = argparse.ArgumentParser(
		prog="make_embedding",
        description="Build Embedding matrices from FastText vectors",
    )

	parser.add_argument(
		"-f", "--force", 
		action="store_true",
		help="Download word embeddings even if prsent and override."
	)

	args = parser.parse_args()

	with open(CONFIG_FILE, "r") as f:
		config = yaml.safe_load(f)
	
	model_config = config.get("model")

	if not model_config:
		raise RuntimeError(f"no model config provided in {CONFIG_FILE}")

	embs_config = model_config.get("embeddings")

	if not embs_config:
		raise RuntimeError(f"no embeddings config provided for model {CONFIG_FILE}")

	vocab_config = model_config.get("vocab")

	if not vocab_config:
		raise RuntimeError(f"no vocab config provided in {CONFIG_FILE}")

	# what embeddings matrices do we need to build?
	# if embeddings file exist at 'path', skip
	# otherwise we need to pull the weights and build
	need_to_build = []

	for sentence_type in embs_config.keys():
		word_embeddings_path = embs_config[sentence_type].get("path")

		if args.force or not Path(word_embeddings_path).is_file():
			vocab_entry = vocab_config.get(sentence_type)

			if not vocab_entry:
				raise RuntimeError(f"no vocab.{sentence_type} config provided in {CONFIG_FILE}")

			need_to_build.append({
				"path": word_embeddings_path,
				"lang": embs_config[sentence_type].get("lang"),
				"vocab_path": vocab_entry.get("path"),
			})

	if len(need_to_build) == 0:
		print("Skipping build, Found embedding files.")

	for item in need_to_build:
		print(f"building: {item}")

		lang = item.get("lang")
		# download amd build matrix
		emb = embedding_matrix_from_words(lang, item.get("vocab_path"))
		# save
		torch.save(emb.state_dict(), item.get("path"))
		# remove fasttext files
		clean_up(lang)