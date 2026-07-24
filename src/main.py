import torch.nn as nn
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset
from typing import Literal, List, Tuple
from torch.nn.utils.rnn import pad_sequence
from model import AttnEncoderDecoder

torch.manual_seed(99)

def read_sentences(split: str, sentence_type: Literal["src", "target"]) -> List[str]:
	with open(f"data/{split}/{sentence_type}.txt", "r", encoding="utf-8") as f:
		return f.read().splitlines()

class NMTDataset(Dataset):
	def __init__(self, split: str, src_tokenizer: Tokenizer, target_tokenizer: Tokenizer):
		super().__init__()
		self.src = read_sentences(split, "src")
		self.target = read_sentences(split, "target")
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

if __name__ == "__main__":
	en_tok = Tokenizer.from_file(
		"data/vocab_en.json"
	)
	es_tok = Tokenizer.from_file(
		"data/vocab_es.json"
	)
	validation_dataset = NMTDataset(
		split="validation",
		src_tokenizer=en_tok,
		target_tokenizer=es_tok
	)

	pad_id = es_tok.get_vocab()["<PAD>"]

	loader = DataLoader(
		dataset=validation_dataset,
		batch_size=32,
		shuffle=True,
		collate_fn=CollateFn(pad_id=pad_id)
	)

	X, Y, seq_lens = next(iter(loader))

	model = AttnEncoderDecoder(
		src_word_embeddings_file="data/embedding_en.pth",
		target_word_embeddings_file="data/embedding_es.pth",
		annotation_size=500,
		decoder_hidden_size=500,
		target_vocab_size=es_tok.get_vocab_size()
	)

	logits = model(X, Y, seq_lens)

	log_probs = F.log_softmax(logits, dim=-1)
	B, Ty, V = log_probs.shape

	L = F.nll_loss(
		log_probs.view(B*Ty, V),
		Y[:, 1:].contiguous().view(-1), # skip <SOS>
		ignore_index=pad_id
	)
	print(L.item())