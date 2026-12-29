# Thai Bias Lab inference

Run CPU inference locally with Python 3.12.

```sh
cd services/inference_app
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
gunicorn --bind 127.0.0.1:6000 --workers 1 --threads 2 --timeout 180 'app:create_app()'
```

The app uses paired tokenizer files and safe model weights from the pinned Hugging Face checkpoint. To supply weights locally, set `MODEL_PATH` to a directory containing the model config, safetensors weights and tokenizer files. `MODEL_REVISION` can select a revision for an explicitly configured Hub model. One worker loads one copy of the checkpoint.

- `GET /api/health` succeeds after model initialization.
- `POST /api/predict` accepts `{"text":"ทุกคนมีสิทธิเท่าเทียมกัน"}`. Text is limited to 5,000 characters and a 128 KiB JSON body. The tokenizer handles up to 128 tokens.
- Run the request contract tests with `python -m unittest -v` from this directory.

The web service processes submitted text in memory. Review reverse-proxy logging and rate limits before exposing the demo. Use an HTTPS ingress for any public deployment. The model can misread context, including human counter-speech, and requires human review.
