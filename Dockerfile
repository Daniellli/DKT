# DKT (transparent-object video depth, 1.3B model): headless inference and
# evaluation on TransPhy3D-Test.
#
#   docker build -t dkt:demo .
#   docker/fetch_data.sh <data>          # weights 6.4 GB, sequences 3.5 GB
#   docker run --rm --gpus all --memory=24g --user "$(id -u):$(id -g)" \
#       -e HOME=/tmp -v <data>:/data dkt:demo
#
# Results are written to <data>/out. About 45 minutes on an RTX 3090 (8 GB of
# GPU memory). -e LIMIT=1 runs one sequence of each set (a sample, without a
# verdict), -e REUSE=1 continues an interrupted run.
FROM python:3.10-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10

RUN pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 numpy==1.26.4 \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cu118

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libx11-6 \
    && rm -rf /var/lib/apt/lists/*

# requirements.txt, pinned to versions of December 2025 (the release date).
RUN pip install transformers==4.57.3 huggingface_hub==0.36.0 modelscope==1.33.0 \
    safetensors==0.7.0 einops==0.8.1 ftfy==6.3.1 regex accelerate==1.12.0 \
    loguru==0.7.3 sentencepiece==0.2.1 imageio==2.37.2 imageio-ffmpeg==0.6.0 \
    matplotlib==3.10.8 trimesh==4.10.1 scipy==1.15.3 tqdm==4.67.1 \
    opencv-python-headless==4.11.0.86 gguf==0.17.1
RUN pip install open3d-cpu==0.19.0

# requirements.txt takes the main branch of MoGe, which has moved to MoGe-3
# since; this is the commit that was current when DKT was released. Without its
# dependencies: gradio is only for its own viewer.
RUN pip install --no-deps \
    "git+https://github.com/EasternJournalist/utils3d.git@3fab839f0be9931dac7c8488eb0e1600c236e183" \
    "git+https://github.com/EasternJournalist/pipeline.git@866f059d2a05cde05e4a52211ec5051fd5f276d6" \
    "git+https://github.com/microsoft/MoGe.git@07444410f1e33f402353b99d6ccd26bd31e469e8"

WORKDIR /opt/dkt
COPY dkt dkt
COPY tools tools
COPY docker docker
ENV PYTHONPATH=/opt/dkt PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 \
    DATA_DIR=/data
RUN useradd --uid 1000 --create-home dkt
USER dkt
RUN python -c "import dkt.pipelines.pipelines"
CMD ["python", "docker/run_demo.py"]
