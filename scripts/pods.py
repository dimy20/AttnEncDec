import argparse
import json
import os
from pathlib import Path

import runpod
import boto3
from botocore.config import Config
from dotenv import load_dotenv

load_dotenv()

GPUS = [
    "NVIDIA RTX 2000 Ada Generation",
    "NVIDIA RTX 4000 Ada Generation",
    "NVIDIA RTX A4500"
]

IMAGE_NAME = "enzost4/attn-enc-dec"
VOLUME_MOUNTH_PATH = "/workspace"
NETWORK_VOLUME_ID = "une4cgh9oi"
RUNPOD_API_KEY = os.environ.get("RUNPOD_API_KEY")
BUCKET_NAME = os.environ.get("BUCKET_NAME")

runpod.api_key = RUNPOD_API_KEY

def start_run(config_path: str, gpu_id: int = 0):
    config_name = Path(config_path).name
    run_name = Path(config_path).stem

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

    print(f"Uploading : {config_path}")
    s3.upload_file(config_path, Bucket=BUCKET_NAME, Key=config_name)

    ret = runpod.create_pod(
        name=f"attn-enc-dec-{run_name}",
        env={
            "CHECKPOINT_DIR": run_name,
            "CONFIG_FILE": f"{VOLUME_MOUNTH_PATH}/{config_name}",
            "RUNPOD_API_KEY": RUNPOD_API_KEY
        },
        network_volume_id=NETWORK_VOLUME_ID,
        image_name=IMAGE_NAME,
        volume_mount_path=VOLUME_MOUNTH_PATH,
        container_disk_in_gb=20,
        gpu_type_id=GPUS[gpu_id],
    )
    print(json.dumps(ret, indent=4))

def terminate_pod(pod_id: str):
    if not pod_id:
        raise ValueError("no pod id given (pass one, or set RUNPOD_POD_ID)")

    res = runpod.terminate_pod(pod_id=pod_id)
    if res:
        print(json.dumps(res, indent=4))

def list_gpus():
    for i, gpu in enumerate(GPUS):
        print(f"{i}: {gpu}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(prog="pods")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="upload a config and start a training pod")
    run_parser.add_argument("config_path")
    run_parser.add_argument("--gpu-id", type=int, default=0)

    terminate_parser = subparsers.add_parser("terminate", help="terminate a pod")
    terminate_parser.add_argument("pod_id", nargs="?", default=os.environ.get("RUNPOD_POD_ID"))

    subparsers.add_parser("list-gpus", help="list available gpu indexes")

    args = parser.parse_args()

    if args.command == "run":
        start_run(args.config_path, args.gpu_id)
    elif args.command == "terminate":
        terminate_pod(args.pod_id)
    elif args.command == "list-gpus":
        list_gpus()
