from model import AttnEncoderDecoder
from torch.utils.data import DataLoader
import torch
import os
from tqdm import tqdm
import torch.nn.functional as F
from typing import List, Tuple, Optional, TypedDict
import itertools

from config import (
	Config, 
	SRC_EMB_FILE, 
	TARGET_EMB_FILE
)

def build_model(config: Config, target_vocab_size: int, device: str) -> AttnEncoderDecoder:
	return AttnEncoderDecoder(
		src_word_embeddings_file=SRC_EMB_FILE,
		target_word_embeddings_file=TARGET_EMB_FILE,
		annotation_size=config["annotation_size"],
		decoder_hidden_size=config["decoder_hidden_size"],
		decoder_maxout_size=config["decoder_maxout_size"],
		attention_alignment_width=config["attention_alignment_width"],
		target_vocab_size=target_vocab_size,
		freeze_word_embeddings=True,
		device=device,
	)

class HistoryPoint(TypedDict):
	batch_count: int
	train_loss: float
	val_loss: float

def save_checkpoint(
		path: str,
		model: AttnEncoderDecoder,
		optimizer: torch.optim.Optimizer,
		epoch: int,
		lr: float,
		weight_decay: float,
		losses: List[HistoryPoint],
		running_nll: float = 0.0,
		batch_count: int = 0):
	state_dict = {
		"model": model.state_dict(),
		"optimizer": optimizer.state_dict(),
		"epoch": epoch,
		"train_losses": losses,
		"lr": lr,
		"weight_decay": weight_decay,
		# so the train-loss running average can keep smoothing across resumes
		# instead of resetting to zero on every new process.
		"running_nll": running_nll,
		"batch_count": batch_count,
	}
	torch.save(state_dict, path)

def load_checkpoint(
		path: str,
		model: AttnEncoderDecoder,
		optimizer: torch.optim.Optimizer,
		device: str) -> Tuple[int, float, int]:
	checkpoint = torch.load(path, map_location=device, weights_only=True)
	model.load_state_dict(checkpoint["model"])
	optimizer.load_state_dict(checkpoint["optimizer"])
	# .get(...) defaults so checkpoints saved before this field existed still load.
	return checkpoint["epoch"], checkpoint.get("running_nll", 0.0), checkpoint.get("batch_count", 0)

@torch.no_grad()
def evaluate(model: AttnEncoderDecoder,
			 val_loader: DataLoader,
			 pad_id: int,
			 device: str) -> float:

	was_training = model.training
	model.eval()

	total_loss = 0.0
	total_tokens = 0

	for X, Y, seq_lens in val_loader:
		X = X.to(device)
		Y = Y.to(device)

		logits = model(X, Y, seq_lens)
		log_probs = F.log_softmax(logits, dim=-1)

		B, Ty, V = log_probs.shape
		target = Y[:, 1:].contiguous().view(-1)

		loss = F.nll_loss(
			log_probs.view(B*Ty, V),
			target,
			ignore_index=pad_id,
			reduction="sum"
		)

		total_loss += loss.item()
		total_tokens += (target != pad_id).sum().item()

	if was_training:
		model.train()

	return total_loss / total_tokens

def train(model:AttnEncoderDecoder,
		  loader: DataLoader,
		  lr: float,
		  epochs: int,
		  device: str,
		  pad_id: int,
		# 1 epoch is large, so we might not want to run an entire epoch and cap it at some k=desired_amount_of_batches.
		# this parameter controls that, by default 1.0, meaning all batches.
		  epoch_size: float = 1.0,
		  weight_decay: float = 0.01,
		  report_interval: int = 100,
		# if given, periodically evaluate on val_loader and record (train_loss, val_loss)
		# pairs together, so they can be plotted against each other later.
		  val_loader: Optional[DataLoader] = None,
		  num_validations: int = 5,
		# pass an already-built (optionally resumed) optimizer to reuse its state;
		# otherwise a fresh AdamW is created.
		  optimizer: Optional[torch.optim.Optimizer] = None,
		# if given, save a checkpoint (named by epoch number) after every epoch.
		  checkpoint_dir: Optional[str] = None,
		# epoch count already completed before this call, so checkpoint numbering
		# and the saved "epoch" field stay correct across resumes.
		  start_epoch: int = 0,
		# running-average state from a resumed checkpoint, so the loss average
		# keeps smoothing across the whole run instead of resetting to zero.
		  running_nll: float = 0.0,
		  batch_count: int = 0,
		  ) -> Tuple[List[HistoryPoint], torch.optim.Optimizer]:

	verbose = False
	history: List[HistoryPoint] = []
	report_count = 0

	if optimizer is None:
		optimizer = torch.optim.AdamW(
			params=model.parameters(),
			lr=lr,
			weight_decay=weight_decay
		)

	num_batches = int(epoch_size * len(loader))
	val_every_reports = None

	if val_loader is not None:
		num_reports = max(1, num_batches // report_interval) #
		val_every_reports = max(1, num_reports // num_validations)

	for i in range(epochs):
		epoch_loader = itertools.islice(loader, num_batches) # cap at num_batches, by default num_batches = len(loader)
		pbar = tqdm(epoch_loader, desc=f"Epoch {i+1}/{epochs}", total=num_batches)
		for X, Y, seq_lens in pbar:
			X = X.to(device)
			Y = Y.to(device)
		# overfit on batch to test
			optimizer.zero_grad()

			logits = model(X, Y, seq_lens)
			log_probs = F.log_softmax(logits, dim=-1)

			B, Ty, V = log_probs.shape

			L = F.nll_loss(
				log_probs.view(B*Ty, V),
				Y[:, 1:].contiguous().view(-1), # skip <SOS>
				ignore_index=pad_id
			)

			running_nll += L.item()

			# gradients
			L.backward()

			postfix = {"loss": f"{L.item():.2f}"}

			if (batch_count + 1) % report_interval == 0:
				avg_nll = running_nll / batch_count
				report_count += 1
				postfix["avg_nll"] = f"{avg_nll:.2f}"
				if verbose:
					print(f"Train NLL : {avg_nll:.2f}")

				if val_loader is not None and report_count % val_every_reports == 0:
					val_loss = evaluate(model, val_loader, pad_id, device)
					history.append(HistoryPoint(batch_count=batch_count + 1, train_loss=avg_nll, val_loss=val_loss))
					postfix["val_loss"] = f"{val_loss:.2f}"

			pbar.set_postfix(postfix)

			# as paper: clip gradients L2 norm to be at most 1.0
			torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

			optimizer.step()

			batch_count += 1

		if checkpoint_dir is not None:
			os.makedirs(checkpoint_dir, exist_ok=True)
			current_epoch = start_epoch + i + 1
			checkpoint_path = f"{checkpoint_dir}/{current_epoch:02d}.pth"
			save_checkpoint(checkpoint_path, model, optimizer,
							 epoch=current_epoch, lr=lr, weight_decay=weight_decay, losses=history,
							 running_nll=running_nll, batch_count=batch_count)
			print(f"epoch {current_epoch} done, checkpoint saved to {checkpoint_path}")

	if val_loader is not None and batch_count > 0:
		final_avg_nll = running_nll / batch_count
		val_loss = evaluate(model, val_loader, pad_id, device)
		history.append(HistoryPoint(batch_count=batch_count, train_loss=final_avg_nll, val_loss=val_loss))

	return history, optimizer

def fit_one_batch(model: AttnEncoderDecoder, 
				  X: torch.Tensor, 
				  Y: torch.Tensor, 
				  seq_lens: torch.Tensor,
				  pad_id: int,
				  device: str,
				  verbose: bool = True,
				  epochs: int = 100):

	lr = 0.001
	losses = []

	optimizer = torch.optim.AdamW(
		params=model.parameters(),
		lr=lr
	)

	X = X.to(device)
	Y = Y.to(device)

	# overfit on batch to test
	pbar = tqdm(range(epochs), desc="Overfitting batch")
	for i in pbar:
		optimizer.zero_grad()

		logits = model(X, Y, seq_lens)
		log_probs = F.log_softmax(logits, dim=-1)

		B, Ty, V = log_probs.shape

		L = F.nll_loss(
			log_probs.view(B*Ty, V),
			Y[:, 1:].contiguous().view(-1), # skip <SOS>
			ignore_index=pad_id
		)

		losses.append(L.item())
		pbar.set_postfix(loss=f"{L.item():.2f}")
		if verbose:
			print(f"{i+1}) Loss: {L.item():.2f}")

		L.backward()

		optimizer.step()

	return losses