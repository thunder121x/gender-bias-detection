# Thai Bias Lab

Thai Bias Lab is a university research project for studying gender bias in Thai social-media text. The team built a browser-based annotation tool, labeled 2,720 records, and published MiniLM and Qwen artifacts with an evaluation report. The web demo serves the six-label MiniLM classifier for exploration and human review.

On the human-annotated binary validation subset of 717 examples, MiniLM achieved **0.565 macro-F1** and **0.561 AUROC**. The report describes a recurring false positive when neutral or supportive comments contain gender-related words or profanity. The study used this human set for validation and model selection. [University project report](report/main_full.pdf)

![Thai Bias Lab showing the sample MiniLM prediction and category scores](docs/demo.png)

## Run the inference demo

```sh
docker build -t thai-bias-lab services/inference_app
docker run --rm -p 127.0.0.1:6000:6000 thai-bias-lab
```

Open `http://127.0.0.1:6000` and try the example. On first startup, the container downloads the pinned public MiniLM checkpoint and tokenizer. The [inference guide](services/inference_app/README.md) describes local model loading, request limits, and verification.

## Pipeline

```
scrape (YouTube/TikTok/Twitter)        services/scraper
        │
cluster topics (BERTopic, Thai)        services/clustering, services/visualization
        │
annotate (guideline + web tool)        services/annotator, docs/annotation-guideline.md
        │
synthesize training data (Gemini)      services/synthesizer, services/prompteng
        │
fine-tune classifiers                  services/finetuning (MiniLM), services/lora_finetuning (Qwen LoRA)
        │
auto-analyze errors                    services/auto_analysis
        │
inference web app (Flask)              services/inference_app
```

## Repository structure

| Path | What it is |
|------|------------|
| [services/scraper/](services/scraper/) | YouTube / TikTok / Twitter comment scrapers (Playwright, Selenium, API) |
| [services/clustering/](services/clustering/) | BERTopic topic-modeling pipeline for Thai text |
| [services/visualization/](services/visualization/) | BERTopic visualization notebooks |
| [services/annotator/](services/annotator/) | Web-based annotation tool (Vite + Tailwind) |
| [services/synthesizer/](services/synthesizer/) | Gemini-based synthetic training-data generator |
| [services/prompteng/](services/prompteng/) | Prompt-engineering experiments |
| [services/finetuning/](services/finetuning/) | MiniLM classifier fine-tuning (H100 scripts in `scripts/`) |
| [services/lora_finetuning/](services/lora_finetuning/) | Qwen 3.5 2B LoRA span detector (Unsloth) |
| [services/auto_analysis/](services/auto_analysis/) | Automated error analysis with Gemini validation |
| [services/inference_app/](services/inference_app/) | Flask web app serving the trained classifier |
| [data/](data/) | Annotated datasets (CSV, tracked in git) |
| [notebooks/](notebooks/) | Exploration & training notebooks |
| [docs/](docs/) | Annotation guideline, data format spec, fine-tuning guides |
| [report/](report/) | Senior project report (LaTeX source + compiled PDF) |
| [models/](models/) | Model weights — load from Hugging Face, see [models/README.md](models/README.md) |

## Data & Models

**Models and training data are published on Hugging Face** — everything needed
to run or retrain:

| Artifact | Hugging Face |
|----------|--------------|
| MiniLM gender-bias classifier | [thunder121x/thai-gender-bias-classifier-minilm](https://huggingface.co/thunder121x/thai-gender-bias-classifier-minilm) |
| Qwen 3.5 2B span-extraction LoRA | [thunder121x/thai-gender-bias-span-extraction-qwen3.5-2b](https://huggingface.co/thunder121x/thai-gender-bias-span-extraction-qwen3.5-2b) |
| Fine-tuning training data | [thunder121x/thai-gender-bias-training-data](https://huggingface.co/datasets/thunder121x/thai-gender-bias-training-data) |
| CREST base model (upstream) | [repelloai/CREST-Base](https://huggingface.co/repelloai/CREST-Base) |

See [models/README.md](models/README.md) for loading options.

Small annotated datasets (~3MB) are tracked in [data/](data/).

## Setup

Requires Python 3.11+.

```bash
git clone https://github.com/thunder121x/gender-bias-detection.git
cd gender-bias-detection
cp .env.example .env        # fill in GEMINI_API_KEY etc.
```

Each service is self-contained — install its own dependencies:

```bash
# example: run the inference web app — model loads straight from Hugging Face
pip install -r services/inference_app/requirements.txt
MODEL_PATH=thunder121x/thai-gender-bias-classifier-minilm \
    python services/inference_app/app.py
```

To use a local copy instead, download from the Hub into `models/`
(see [models/README.md](models/README.md)) and run without `MODEL_PATH`.

Services with a `pyproject.toml` (scraper, clustering, prompteng, synthesizer) can be
installed with `pip install -e services/<name>` or [uv](https://docs.astral.sh/uv/).

## Documentation

- [Annotation guideline](docs/annotation-guideline.md) — label definitions, decision rules (Thai)
- [Data format specification](docs/data-format-specification.md) — dataset schemas
- [Fine-tuning guide](docs/finetuning-guide.md) — task definition, training protocol, evaluation
- [H100 training guide](docs/h100-training-guide.md) — GPU setup, presets, troubleshooting
- [Synthesis prompt example](docs/example-prompt-synthesize.md)

## Authors

- **Nanphat Tongsirisukool** — nanphatx@hotmail.com
- **Natcha Trairattanasak** — pnbookclub@gmail.com

## License

[MIT](LICENSE)
