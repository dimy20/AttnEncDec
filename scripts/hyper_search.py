import sys
import os
import time
import random
import itertools
import logging
import gc
import math
from typing import TypedDict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
import pandas as pd
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

from model import AttnEncoderDecoder
from data import NMTDataset, CollateFn
from train import train, save_checkpoint, HistoryPoint

SEED = 99

SRC_EMB_FILE = "data/embedding_en.pth"
TARGET_EMB_FILE = "data/embedding_es.pth"
VOCAB_EN_FILE = "data/vocab_en.json"
VOCAB_ES_FILE = "data/vocab_es.json"

EPOCH_SIZE = 0.1
TRAIN_EPOCHS = 1
VAL_BATCH_SIZE = 64
NUM_EXPERIMENTS = 10
NUM_VALIDATIONS = 5  # this many (train_loss, val_loss) points recorded per config, for plotting later
MAX_SWEEP_SECONDS = 12 * 3600

CHECKPOINT_ROOT = "checkpoints/hyper_search"
RESULTS_ROOT = "results"

ARCH = dict(
	annotation_size=500,
	decoder_hidden_size=500,
	decoder_maxout_size=500,
	attention_alignment_width=500,
)


class Config(TypedDict):
	annotation_size: int
	decoder_hidden_size: int
	decoder_maxout_size: int
	attention_alignment_width: int
	lr: float
	weight_decay: float
	batch_size: int


class Result(TypedDict):
	config_id: int
	status: str  # "ok" | "nan" | "oom" | "error"
	error_message: str
	train_loss_final: Optional[float]
	val_loss: Optional[float]
	val_ppl: Optional[float]
	duration_sec: float
	checkpoint_path: str
	is_best: bool


def sample_configs(num_experiments: int, seed: int) -> List[Config]:
	lr_grid = torch.logspace(-4, -2, 5).tolist()
	weight_decay_grid = torch.logspace(-6, -2, 5).tolist()
	batch_size_grid = [32, 64, 128]

	all_combos = list(itertools.product(lr_grid, weight_decay_grid, batch_size_grid))
	sampled = random.Random(seed).sample(all_combos, k=min(num_experiments, len(all_combos)))

	configs = []
	for lr, weight_decay, batch_size in sampled:
		configs.append(Config(
			lr=lr,
			weight_decay=weight_decay,
			batch_size=batch_size,
			**ARCH,
		))
	return configs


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


def run_single_config(config: Config,
					   config_id: int,
					   train_dataset: NMTDataset,
					   val_loader: DataLoader,
					   pad_id: int,
					   target_vocab_size: int,
					   device: str,
					   logger: logging.Logger):

	def make_result(status: str, duration: float, error_message: str = "",
					 train_loss_final: Optional[float] = None,
					 val_loss: Optional[float] = None,
					 val_ppl: Optional[float] = None) -> Result:
		return Result(
			config_id=config_id,
			status=status,
			error_message=error_message,
			train_loss_final=train_loss_final,
			val_loss=val_loss,
			val_ppl=val_ppl,
			duration_sec=duration,
			checkpoint_path="",
			is_best=False,
		)

	t0 = time.monotonic()
	model = None
	optimizer = None

	try:
		torch.manual_seed(SEED)

		train_loader = DataLoader(
			dataset=train_dataset,
			batch_size=config["batch_size"],
			shuffle=True,
			collate_fn=CollateFn(pad_id=pad_id),
		)

		model = build_model(config, target_vocab_size, device)

		history, optimizer = train(
			model,
			train_loader,
			lr=config["lr"],
			epochs=TRAIN_EPOCHS,
			device=device,
			pad_id=pad_id,
			epoch_size=EPOCH_SIZE,
			weight_decay=config["weight_decay"],
			val_loader=val_loader,
			num_validations=NUM_VALIDATIONS,
		)

		duration = time.monotonic() - t0

		if not history:
			logger.warning(f"config {config_id}: no history recorded (run too short?)")
			return make_result("error", duration, error_message="no history recorded"), model, optimizer, history

		train_loss_final = history[-1]["train_loss"]
		val_loss = history[-1]["val_loss"]

		if math.isnan(val_loss) or math.isinf(val_loss):
			logger.warning(f"config {config_id}: diverged (val_loss={val_loss})")
			return make_result("nan", duration, train_loss_final=train_loss_final,
								val_loss=val_loss), model, optimizer, history

		return make_result("ok", duration, train_loss_final=train_loss_final,
							val_loss=val_loss, val_ppl=math.exp(val_loss)), model, optimizer, history

	except torch.cuda.OutOfMemoryError as e:
		torch.cuda.empty_cache()
		duration = time.monotonic() - t0
		logger.warning(f"config {config_id}: OOM - {str(e)[:200]}")
		return make_result("oom", duration, error_message=str(e)[:500]), None, None, []

	except RuntimeError as e:
		torch.cuda.empty_cache()
		duration = time.monotonic() - t0
		logger.warning(f"config {config_id}: RuntimeError - {str(e)[:200]}")
		return make_result("error", duration, error_message=str(e)[:500]), None, None, []

	except Exception as e:
		duration = time.monotonic() - t0
		logger.warning(f"config {config_id}: error - {str(e)[:200]}")
		return make_result("error", duration, error_message=str(e)[:500]), None, None, []


def setup_logger(run_id: str) -> logging.Logger:
	logger = logging.getLogger("hyper_search")
	logger.setLevel(logging.INFO)
	logger.handlers.clear()

	fmt = logging.Formatter("%(asctime)s %(message)s")

	file_handler = logging.FileHandler(f"{RESULTS_ROOT}/hyper_search_{run_id}.log")
	file_handler.setFormatter(fmt)
	logger.addHandler(file_handler)

	stream_handler = logging.StreamHandler(sys.stdout)
	stream_handler.setFormatter(fmt)
	logger.addHandler(stream_handler)

	return logger


if __name__ == "__main__":
	device = "cuda" if torch.cuda.is_available() else "cpu"

	os.makedirs(RESULTS_ROOT, exist_ok=True)

	run_id = time.strftime("%Y%m%d_%H%M%S")
	logger = setup_logger(run_id)

	if device != "cuda":
		logger.warning("CUDA not available - running on CPU, this is NOT what this script is meant for")

	logger.info(f"run_id={run_id} device={device}")

	os.makedirs(f"{CHECKPOINT_ROOT}/{run_id}", exist_ok=True)

	en_tok = Tokenizer.from_file(VOCAB_EN_FILE)
	es_tok = Tokenizer.from_file(VOCAB_ES_FILE)
	pad_id = es_tok.get_vocab()["<PAD>"]
	target_vocab_size = es_tok.get_vocab_size()

	train_dataset = NMTDataset(split="train", src_tokenizer=en_tok, target_tokenizer=es_tok)

	val_dataset = NMTDataset(split="validation", src_tokenizer=en_tok, target_tokenizer=es_tok)
	val_loader = DataLoader(
		dataset=val_dataset,
		batch_size=VAL_BATCH_SIZE,
		shuffle=False,
		collate_fn=CollateFn(pad_id=pad_id),
	)

	configs = sample_configs(NUM_EXPERIMENTS, SEED)
	logger.info(f"sampled {len(configs)} configs")

	results_csv_path = f"{RESULTS_ROOT}/hyper_search_{run_id}.csv"
	history_csv_path = f"{RESULTS_ROOT}/hyper_search_{run_id}_history.csv"
	best_val_loss = float("inf")
	best_ckpt_path = None
	sweep_start = time.monotonic()

	status_counts = {}

	for config_id, config in enumerate(configs):
		if time.monotonic() - sweep_start > MAX_SWEEP_SECONDS:
			logger.info(f"wall-clock budget exceeded, stopping early at {config_id}/{len(configs)}")
			break

		logger.info(f"config {config_id} starting: {config}")

		result, model, optimizer, history = run_single_config(
			config, config_id, train_dataset, val_loader, pad_id, target_vocab_size, device, logger
		)

		status_counts[result["status"]] = status_counts.get(result["status"], 0) + 1

		is_best = result["status"] == "ok" and result["val_loss"] < best_val_loss

		if is_best:
			tmp_path = f"{CHECKPOINT_ROOT}/{run_id}/cfg{config_id:02d}.pth.tmp"
			new_ckpt_path = f"{CHECKPOINT_ROOT}/{run_id}/cfg{config_id:02d}_valloss{result['val_loss']:.4f}.pth"
			try:
				save_checkpoint(
					tmp_path, model, optimizer,
					epoch=TRAIN_EPOCHS, lr=config["lr"],
					weight_decay=config["weight_decay"], losses=[],
				)
				os.replace(tmp_path, new_ckpt_path)

				if best_ckpt_path is not None:
					try:
						os.remove(best_ckpt_path)
					except OSError:
						pass

				best_val_loss = result["val_loss"]
				best_ckpt_path = new_ckpt_path
				result["checkpoint_path"] = new_ckpt_path
				result["is_best"] = True
				logger.info(f"config {config_id}: new best (val_loss={result['val_loss']:.4f}) -> {new_ckpt_path}")
			except Exception as e:
				logger.warning(f"config {config_id}: checkpoint save failed - {str(e)[:200]}")

		del model, optimizer
		gc.collect()
		if device == "cuda":
			torch.cuda.empty_cache()

		row = {**config, **result, "run_id": run_id}
		try:
			pd.DataFrame([row]).to_csv(
				results_csv_path, mode="a",
				header=not os.path.exists(results_csv_path), index=False,
			)
		except Exception as e:
			logger.warning(f"config {config_id}: failed to write CSV row - {str(e)[:200]}")

		if history:
			try:
				history_rows = [{"config_id": config_id, **point} for point in history]
				pd.DataFrame(history_rows).to_csv(
					history_csv_path, mode="a",
					header=not os.path.exists(history_csv_path), index=False,
				)
			except Exception as e:
				logger.warning(f"config {config_id}: failed to write history CSV rows - {str(e)[:200]}")

		logger.info(f"config {config_id} done: status={result['status']} "
					f"val_loss={result['val_loss']} duration={result['duration_sec']:.1f}s")

	logger.info(f"sweep finished: {status_counts}")
	logger.info(f"best_val_loss={best_val_loss} best_checkpoint={best_ckpt_path}")
	logger.info(f"results: {results_csv_path}  history (train_loss/val_loss over time, per config_id): {history_csv_path}")
