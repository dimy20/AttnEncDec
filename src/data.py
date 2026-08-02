from typing import List, Tuple
from tokenizers import Tokenizer
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import torch

MAX_WORDS = 50

def read_sentences(split: str) -> List[str]:
	with open(f"data/{split}/src.txt", "r", encoding="utf-8") as f:
		src_lines = f.read().splitlines()

	with open(f"data/{split}/target.txt", "r", encoding="utf-8") as f:
		target_lines = f.read().splitlines()

	assert len(src_lines) == len(target_lines)

	src_filtered = []
	target_filtered = []
	VARIATION_TOL = 10

	for src_sentence, target_sentence in zip(src_lines, target_lines):
		src_words = src_sentence.split()
		target_words = target_sentence.split()

		n = len(src_words)
		m = len(target_words)

		if n <= MAX_WORDS and m <= MAX_WORDS and abs(n-m) <= VARIATION_TOL:
			src_filtered.append(src_sentence)
			target_filtered.append(target_sentence)

	return src_filtered, target_filtered

class NMTDataset(Dataset):
	def __init__(self, split: str, src_tokenizer: Tokenizer, target_tokenizer: Tokenizer):
		super().__init__()
		self.src, self.target = read_sentences(split)
		self.src_tokenizer = src_tokenizer
		self.target_tokenizer = target_tokenizer
		assert len(self.src) == len(self.target)

	def __len__(self) -> int:
		return len(self.src)

	def __getitem__(self, index) -> Tuple[torch.Tensor, torch.Tensor]:
		x = self.src[index]
		y = self.target[index]
		x_ids = self.src_tokenizer.encode(x).ids
		y_ids = self.target_tokenizer.encode(y).ids
		return torch.tensor(x_ids), torch.tensor(y_ids)

class CollateFn:
	def __init__(self, pad_id: int):
		self.pad_id = pad_id

	def __call__(self, batch):
		#[(I1, x1, y1), (I2, x2, y2), ....]
		X = []
		Y = []
		seq_lengths = []
		#row_indices = []

		for item in batch:
			xi, yi = item
			X.append(xi)
			Y.append(yi)
			seq_lengths.append(len(xi))
			
		seq_lengths = torch.tensor(seq_lengths)
		seq_lengths, perm_idx = torch.sort(seq_lengths, 0, descending=True)

		X = pad_sequence(X, batch_first=True, padding_value=self.pad_id)
		Y = pad_sequence(Y, batch_first=True, padding_value=self.pad_id)

		# use sorted permutation
		X = X[perm_idx]
		Y = Y[perm_idx]

		return X, Y, seq_lengths