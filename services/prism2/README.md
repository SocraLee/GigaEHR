# PRISM2 service

Answers slide questions with PRISM2 on one GPU, over HTTP at `127.0.0.1:8765`.

## Inputs

- PRISM2 and Phi-3-mini-128k-instruct model folders.
- Two manifests per dataset, development and sealed. One row per `case_id`, with `embedding_id` and `embedding_path`;
  optional `slide_id`. No other column is accepted.
- `datasets.json`, written like `datasets.example.json`, with the manifest paths.

## Run

Use absolute paths. Every folder is mounted at the same path as on the host.

```bash
export PRISM2_MODEL_DIR=/path/to/models/Prism2
export PRISM2_TEXT_DECODER_DIR=/path/to/models/Phi-3-mini-128k-instruct
export PRISM2_DATA_DIR=/path/to/slides                       # datasets.json, manifests and embeddings
export PRISM2_DATASET_REGISTRY=$PRISM2_DATA_DIR/datasets.json
export PRISM2_JOB_ROOT=/path/to/prism2-jobs                  # results, also read by GigaEHR
export PRISM2_DELIVERY_TOKEN=<a private token>
mkdir -p "$PRISM2_JOB_ROOT"

# from the repository root; the base image needs PyTorch, Transformers, flash-attn and safetensors
docker build -f services/prism2/Dockerfile --build-arg BASE_IMAGE=<base image> -t gigaehr-prism2 .

docker run --rm --gpus device=0 --network host --user "$(id -u):$(id -g)" \
  -v "$PRISM2_MODEL_DIR:$PRISM2_MODEL_DIR:ro" \
  -v "$PRISM2_TEXT_DECODER_DIR:$PRISM2_TEXT_DECODER_DIR:ro" \
  -v "$PRISM2_DATA_DIR:$PRISM2_DATA_DIR:ro" \
  -v "$PRISM2_JOB_ROOT:$PRISM2_JOB_ROOT" \
  -e PRISM2_MODEL_DIR -e PRISM2_TEXT_DECODER_DIR -e PRISM2_DATASET_REGISTRY \
  -e PRISM2_JOB_ROOT -e PRISM2_DELIVERY_TOKEN \
  gigaehr-prism2

curl http://127.0.0.1:8765/health
```

Run GigaEHR on the same machine, with this block in the config:

```yaml
multimodal:
  enabled: true
  providers:
    - backend: prism2
      service_url: http://127.0.0.1:8765
      dataset_id: <name in datasets.json>
      delivery_token_env: PRISM2_DELIVERY_TOKEN
```
