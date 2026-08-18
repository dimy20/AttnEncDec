import torch
from torch.utils.data import DataLoader
from model import truncate_until_eos
import pandas as pd
from data import CollateFn, NMTDataset
from train import train
from config import model_from_config, get_device
import yaml
import os
from dotenv import load_dotenv
load_dotenv()

torch.manual_seed(99)
CONFIG_FILE = os.environ.get("CONFIG_FILE")

if __name__ == "__main__":
	with open(CONFIG_FILE, "r") as f:
		config = yaml.safe_load(f)

	device = get_device()
	model, en_tok, es_tok, _ = model_from_config(config, device=device)

	device = get_device()

	train_dataset = NMTDataset(
		split="validation",
		src_tokenizer=en_tok,
		target_tokenizer=es_tok
	)

	pad_id = es_tok.get_vocab()["<PAD>"]
	batch_size = config.get("training").get("batch_size")

	loader = DataLoader(
		dataset=train_dataset,
		batch_size=batch_size,
		shuffle=True,
		collate_fn=CollateFn(pad_id=pad_id)
	)

	EOS = es_tok.get_vocab()["<EOS>"]

	X, Y, seq_lens = next(iter(loader))
	X = X.to(device)
	Y = Y.to(device)

	res = model.generate_beam_search(
		X,
		X_lengths=seq_lens,
		start_tok_idx=es_tok.get_vocab()["<SOS>"],
		end_tok_idx=es_tok.get_vocab()["<EOS>"],
		beam_width=3
	)

	EOS = es_tok.get_vocab()["<EOS>"]
	predicted_indices = truncate_until_eos(res, EOS)

	src = []
	generated_translation = []
	real_translation = []

	for i in range(X.shape[0]):
		src.append(en_tok.decode(X[i].tolist()))
		real_translation.append(es_tok.decode(Y[i].tolist()))
		generated_translation.append(es_tok.decode(predicted_indices[i]))

	df = pd.DataFrame({
		"original": src,
		"transalation": real_translation,
		"model": generated_translation
	})

	df.to_csv("misc/experiments/run2_04_beam.csv", index=False)
