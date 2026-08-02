import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch.utils.data import DataLoader
from model import AttnEncoderDecoder, truncate_until_eos
from tqdm import tqdm
import pandas as pd
from data import CollateFn, NMTDataset
from train import train

torch.manual_seed(99)

def get_device() -> str:
	return "cuda" if torch.cuda.is_available() else "cpu"

def model_from_checkpoint(path: str, device: str) -> AttnEncoderDecoder:
	checkpoint = torch.load(path, weights_only=True)
	model = AttnEncoderDecoder(
		src_word_embeddings_file="data/embedding_en.pth",
		target_word_embeddings_file="data/embedding_es.pth",
		annotation_size=500,
		decoder_hidden_size=500,
		decoder_maxout_size=500,
		attention_alignment_width=500,
		target_vocab_size=es_tok.get_vocab_size(),
		freeze_word_embeddings=True,
		device=device
	)
	model.load_state_dict(checkpoint)
	return model

if __name__ == "__main__":
	batch_size = 32
	device = get_device()

	en_tok = Tokenizer.from_file(
		"data/vocab_en.json"
	)
	es_tok = Tokenizer.from_file(
		"data/vocab_es.json"
	)

	train_dataset = NMTDataset(
		split="validation",
		src_tokenizer=en_tok,
		target_tokenizer=es_tok
	)

	pad_id = es_tok.get_vocab()["<PAD>"]

	loader = DataLoader(
		dataset=train_dataset,
		batch_size=batch_size,
		shuffle=True,
		collate_fn=CollateFn(pad_id=pad_id)
	)

	model = AttnEncoderDecoder(
		src_word_embeddings_file="data/embedding_en.pth",
		target_word_embeddings_file="data/embedding_es.pth",
		annotation_size=500,
		decoder_hidden_size=500,
		decoder_maxout_size=500,
		attention_alignment_width=500,
		target_vocab_size=es_tok.get_vocab_size(),
		freeze_word_embeddings=True,
		device=device
	)

	EOS = es_tok.get_vocab()["<EOS>"]

	X, Y, seq_lens = next(iter(loader))
	X = X.to(device)
	Y = Y.to(device)

	model = model_from_checkpoint("checkpoints/base/01.pth", device)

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

	df.to_csv("01_beam.csv", index=False)