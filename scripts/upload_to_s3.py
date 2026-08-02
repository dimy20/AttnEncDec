import os
from pathlib import Path
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from tqdm import tqdm
from dotenv import load_dotenv
import os
import json
import threading
load_dotenv(override=True)

BUCKET_NAME = os.environ["BUCKET_NAME"]
UPLOAD_TIMEOUT = 180 # seconds, hard cap per file so a hung request can't stall the whole loop

def upload_file_with_timeout(s3_client, local_path, bucket, key, timeout=UPLOAD_TIMEOUT):
	result = {}

	def target():
		try:
			s3_client.upload_file(local_path, Bucket=bucket, Key=key)
		except Exception as e:
			result["error"] = e

	t = threading.Thread(target=target, daemon=True)
	t.start()
	t.join(timeout)

	if t.is_alive():
		raise TimeoutError(f"upload timed out after {timeout}s")
	if "error" in result:
		raise result["error"]

if __name__ == "__main__":
	s3 = boto3.client(
		"s3",
		aws_access_key_id=os.environ["ACCESS_KEY"],
		aws_secret_access_key=os.environ["SECRET_ACCESS_KEY"],
		region_name=os.environ["REGION_NAME"],
		endpoint_url=os.environ["ENDPOINT_URL"],
		config=Config(
			connect_timeout=5,
			read_timeout=120,
			retries={
				"max_attempts": 3,
				"mode": "standard"
			},
			max_pool_connections=4,
			# R2 hangs on the flexible-checksum trailers boto3 sends by default since botocore 1.36
			request_checksum_calculation="when_required",
			response_checksum_validation="when_required"
		)
	)

	upload_count = 0

	files = list(Path("data").rglob("*"))
	files = [str(f) for f in files if not str(f).endswith(".csv") and f.is_file()]

	# build keys
	keys = []

	for f in files:
		keys.append(f.replace("\\", "/"))

	assert len(files) == len(keys), "Impossible"

	N = len(files)

	pbar = tqdm(zip(files, keys), total=N,desc="Uploading file")
	for f, k in pbar:
		postfix = {
			"Uploading" : f
		}
		pbar.set_postfix(postfix)
		try:
			upload_file_with_timeout(s3, f, BUCKET_NAME, k)
			upload_count += 1
		except Exception as e:
			print(f"Failed to upload {f} : {e}")

	print(f"Uploaded : {upload_count} / {N}")