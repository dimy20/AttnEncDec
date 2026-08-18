import sys
import os
import shutil
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from dotenv import load_dotenv

from train import train

from config import (
	model_from_config,
	loaders_from_config,
	get_device
)
import yaml

load_dotenv()

if __name__ == '__main__':
	config_file = os.environ.get("CONFIG_FILE")

	with open(config_file, encoding="utf-8") as f:
		config = yaml.safe_load(f)

	device = get_device()
	model, en_tok, es_tok, checkpoint_state_dict = model_from_config(config, device)

	training_config = config.get("training")

	if training_config:
		pad_id = es_tok.get_vocab()["<PAD>"]

		batch_size = int(training_config.get("batch_size"))
		lr = float(training_config.get("lr"))
		weight_decay = float(training_config.get("weight_decay"))
		epochs = int(training_config.get("epochs"))

		train_loader, val_loader = loaders_from_config(config, pad_id, en_tok, es_tok)

		optimizer = torch.optim.AdamW(
			params=model.parameters(),
			lr=lr,
			weight_decay=weight_decay
		)

		start_epoch = 0
		running_nll = 0.0
		batch_count = 0

		if checkpoint_state_dict:
			optimizer.load_state_dict(checkpoint_state_dict.get("optimizer"))
			start_epoch = checkpoint_state_dict.get("epoch", 0)
			running_nll = checkpoint_state_dict.get("running_nll", 0.0)
			batch_count = checkpoint_state_dict.get("batch_count", 0)

		checkpoint_dir_name = os.environ.get("CHECKPOINT_DIR")

		if not checkpoint_dir_name:
			raise ValueError("CHECKPOINT_DIR is not set")

		checkpoint_dir = f"checkpoints/{checkpoint_dir_name}"

		os.makedirs(checkpoint_dir, exist_ok=True)
		shutil.copy(config_file, f"{checkpoint_dir}/config.yaml")

		# read validation config
		val_config = training_config.get("validation")
		max_no_improvement_tol = val_config.get("max_no_improvement_tolerance")
		max_no_improvement_tol = int(max_no_improvement_tol) if max_no_improvement_tol else None
		num_validations= int(val_config.get("evals_per_epoch"))

		history, optimizer = train(
			model,
			train_loader,
			lr=lr,
			epochs=epochs,
			device=device,
			pad_id=pad_id,
			weight_decay=weight_decay,
			val_loader=val_loader,
			num_validations=num_validations,
			max_no_improvement_tolerance = max_no_improvement_tol,
			optimizer=optimizer,
			checkpoint_dir=checkpoint_dir,
			start_epoch=start_epoch,
			running_nll=running_nll,
			batch_count=batch_count,
		)

		if history:
			print(f"final: train_loss={history[-1]['train_loss']:.4f} val_loss={history[-1]['val_loss']:.4f}")
