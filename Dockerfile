FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates

ADD https://astral.sh/uv/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && rm /uv-installer.sh

ENV PATH="/root/.local/bin:$PATH"
ENV UV_NO_DEV=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# -------------------------
# Dependencies
# -------------------------

COPY pyproject.toml uv.lock ./

RUN uv venv --system-site-packages

RUN uv sync \
    --frozen \
    --no-install-project \
    --no-install-package torch

COPY . .

RUN ln -s /workspace/data data

RUN ln -s /workspace/checkpoints checkpoints

RUN chmod +x entrypoint.sh

ENTRYPOINT ["./entrypoint.sh"]

CMD ["uv", "run", "scripts/train.py"]
