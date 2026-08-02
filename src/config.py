from typing import TypedDict

SRC_EMB_FILE = "data/embedding_en.pth"
TARGET_EMB_FILE = "data/embedding_es.pth"
VOCAB_EN_FILE = "data/vocab_en.json"
VOCAB_ES_FILE = "data/vocab_es.json"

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