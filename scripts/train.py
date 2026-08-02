import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader
from dotenv import load_dotenv

from data import NMTDataset, CollateFn
from train import train, build_model, load_checkpoint
from config import (
	Config,
	ARCH,
	VOCAB_EN_FILE,
	VOCAB_ES_FILE,
)

load_dotenv(override=True)

EPOCHS = int(os.environ.get("EPOCHS", 1))
VAL_BATCH_SIZE = 64
NUM_VALIDATIONS = 5
CHECKPOINT_DIR = f"checkpoints/{os.environ.get('CHECKPOINT_DIR', 'base')}"
RESUME_FROM = os.environ.get("RESUME_FROM")

if __name__ == '__main__':
	config = Config(
		**ARCH,
		batch_size=64,
		lr=1e-03,
		weight_decay=1e-05
	)

	device = "cuda" if torch.cuda.is_available() else "cpu"

	en_tok = Tokenizer.from_file(VOCAB_EN_FILE)
	es_tok = Tokenizer.from_file(VOCAB_ES_FILE)
	pad_id = es_tok.get_vocab()["<PAD>"]
	target_vocab_size = es_tok.get_vocab_size()

	train_dataset = NMTDataset(split="train", src_tokenizer=en_tok, target_tokenizer=es_tok)
	train_loader = DataLoader(
		dataset=train_dataset,
		batch_size=config["batch_size"],
		shuffle=True,
		collate_fn=CollateFn(pad_id=pad_id),
	)

	val_dataset = NMTDataset(split="validation", src_tokenizer=en_tok, target_tokenizer=es_tok)
	val_loader = DataLoader(
		dataset=val_dataset,
		batch_size=VAL_BATCH_SIZE,
		shuffle=False,
		collate_fn=CollateFn(pad_id=pad_id),
	)

	model = build_model(config, target_vocab_size, device)
	optimizer = torch.optim.AdamW(
		params=model.parameters(),
		lr=config["lr"],
		weight_decay=config["weight_decay"],
	)

	start_epoch = 0
	running_nll = 0.0
	batch_count = 0
	if RESUME_FROM is not None:
		start_epoch, running_nll, batch_count = load_checkpoint(RESUME_FROM, model, optimizer, device)
		print(f"resumed from {RESUME_FROM} (epoch {start_epoch})")

	history, optimizer = train(
		model,
		train_loader,
		lr=config["lr"],
		epochs=EPOCHS,
		device=device,
		pad_id=pad_id,
		weight_decay=config["weight_decay"],
		val_loader=val_loader,
		num_validations=NUM_VALIDATIONS,
		optimizer=optimizer,
		checkpoint_dir=CHECKPOINT_DIR,
		start_epoch=start_epoch,
		running_nll=running_nll,
		batch_count=batch_count,
	)

	if history:
		print(f"final: train_loss={history[-1]['train_loss']:.4f} val_loss={history[-1]['val_loss']:.4f}")
