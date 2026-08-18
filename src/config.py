from typing import TypedDict, Tuple, Optional
import torch.nn as nn
import torch
from torch.utils.data import DataLoader
from tokenizers import Tokenizer
from model import AttnEncoderDecoder
from data import NMTDataset, CollateFn

class Config(TypedDict):
	annotation_size: int
	decoder_hidden_size: int
	decoder_maxout_size: int
	attention_alignment_width: int
	lr: float
	weight_decay: float
	batch_size: int

def get_device() -> str:
	return "cuda" if torch.cuda.is_available() else "cpu"

def load_embeddings(embeddings_cfg) -> nn.Embedding:
	embeddings = torch.load(embeddings_cfg.get("path"))
	emb = nn.Embedding.from_pretrained(
		embeddings=embeddings.get("weight"),
		freeze=embeddings_cfg.get("frozen", False)
	)
	return emb

def model_from_config(config, device: str) -> Tuple[AttnEncoderDecoder, Tokenizer, Tokenizer, Optional[dict]]:
	model_config = config.get("model")

	en_tok = Tokenizer.from_file(model_config.get("vocab").get("src").get("path"))
	es_tok = Tokenizer.from_file(model_config.get("vocab").get("target").get("path"))

	model = AttnEncoderDecoder(
		src_word_embeddings=load_embeddings(model_config.get("embeddings").get("src")),
		target_word_embeddings=load_embeddings(model_config.get("embeddings").get("target")),
		annotation_size=model_config.get("annotation_size"),
		decoder_hidden_size=model_config.get("decoder_hidden_size"),
		decoder_maxout_size=model_config.get("decoder_maxout_size"),
		attention_alignment_width=model_config.get("attention_alignment_width"),
		target_vocab_size=es_tok.get_vocab_size(),
		device=device
	)

	checkpoint_config = model_config.get("checkpoint")

	state_dict = None

	if checkpoint_config:
		state_dict = torch.load(checkpoint_config.get("path"), weights_only=True)
		model.load_state_dict(state_dict.get("model"))

	return model, en_tok, es_tok, state_dict

def loaders_from_config(config, pad_id: int, en_tok: Tokenizer, es_tok: Tokenizer) -> Tuple[DataLoader, DataLoader]:
	training_config = config.get("training")
	if not training_config:
		raise ValueError("config missing 'training' section")

	train_dataset = NMTDataset(split="train", src_tokenizer=en_tok, target_tokenizer=es_tok)

	train_loader = DataLoader(
		dataset=train_dataset,
		batch_size=training_config.get("batch_size"),
		shuffle=True,
		collate_fn=CollateFn(pad_id=pad_id),
	)

	val_dataset = NMTDataset(split="validation", src_tokenizer=en_tok, target_tokenizer=es_tok)

	val_loader = DataLoader(
		dataset=val_dataset,
		batch_size=training_config.get("validation").get("batch_size", 32),
		shuffle=False,
		collate_fn=CollateFn(pad_id=pad_id),
	)

	return train_loader, val_loader