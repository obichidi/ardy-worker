# NVIDIA ARDY text-to-motion — RunPod serverless worker.
#
# Build:  docker build -f Dockerfile.ardy -t <registry>/ardy-motion:v1 .
# Deploy: RunPod serverless, 24GB+ VRAM GPU (4090 / L40S / A100 class —
#         the llm2vec text encoder alone wants ~14GB bf16).
#         Set HF_TOKEN if the checkpoint repo requires accepting the
#         NVIDIA Open Model License on Hugging Face.
#
# The handler converts ARDY's npz output to BVH in-worker and returns the
# text (a few hundred KB — under RunPod's output cap; no chunking needed).

FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/runpod-volume/hf-cache

RUN apt-get update && apt-get install -y --no-install-recommends \
        git cmake build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ARDY (Apache-2.0). MotionCorrection has a C++ build — needs cmake above.
RUN git clone --depth 1 https://github.com/nv-tlabs/ardy.git /opt/ardy-src \
    && pip install --no-cache-dir "/opt/ardy-src[all]"

RUN pip install --no-cache-dir runpod

COPY ardy_runpod_handler.py /app/handler.py

# Which ARDY model/skeleton to serve (core = humanoid cskel; also: soma, g1)
ENV ARDY_MODEL=core

# Weights download on first boot into the network volume HF cache, so cold
# start #1 is slow and the rest are fast. Pre-bake them into the image
# instead if no network volume is attached.

CMD ["python", "-u", "/app/handler.py"]
