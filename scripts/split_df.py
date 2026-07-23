import pandas as pd
import os
from typing import List

SPLITS = ["test", "train", "validation"]

def save_txt(fname: str, lines: List[str]):
	with open(fname, "w", encoding="utf-8") as f:
		f.write("\n".join(lines))

if __name__ == '__main__':
	for split in SPLITS:
		os.makedirs(f"data/{split}", exist_ok=True)
		df = pd.read_csv(f"data/{split}.csv").dropna(subset=["english", "spanish"])
		src = df["english"]
		target = df["spanish"]
		save_txt(f"data/{split}/src.txt", src.values.tolist())
		save_txt(f"data/{split}/target.txt", target.values.tolist())