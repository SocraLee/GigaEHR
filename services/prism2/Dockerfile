# BASE_IMAGE provides Python, CUDA, PyTorch, Transformers, flash-attn and safetensors
ARG BASE_IMAGE=prism2-runtime:local
FROM ${BASE_IMAGE}

WORKDIR /app
COPY services/prism2/requirements-service.txt /tmp/requirements-service.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements-service.txt
COPY harness /app/harness
COPY services /app/services

ENV PYTHONPATH=/app \
    HOME=/tmp \
    HF_HOME=/tmp/huggingface \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

CMD ["python", "-m", "services.prism2.app"]
