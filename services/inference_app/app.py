"""Flask app for exploring the Thai Bias Lab MiniLM research classifier."""

import logging
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

MODEL_NAME = "minilm_gender_bias_v2"
HUB_MODEL = "thunder121x/thai-gender-bias-classifier-minilm"
HUB_REVISION = "fbe03df790ad59fbb043fd8a8d63faec5d594fa6"
MAX_TEXT_LENGTH = 5_000

LABEL_DESCRIPTIONS = {
    "GB-ATTACK": "Gender-based attack or harassment",
    "GB-NORMATIVE": "Gender-based normative stereotypes",
    "GB-SEX": "Gender-based sexual harassment or inappropriate content",
    "neutral": "Neutral text with no gender bias detected",
    "meta_counter": "Commentary countering gender bias",
    "gendered_insult": "Gendered insult or derogatory language",
}


def load_predictor():
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForSequenceClassification, PreTrainedTokenizerFast

    local_model = Path(__file__).resolve().parent / "../../models" / MODEL_NAME
    model_path = os.getenv("MODEL_PATH") or (str(local_model) if local_model.is_dir() else HUB_MODEL)
    options = {"trust_remote_code": False}
    if model_path == HUB_MODEL or os.getenv("MODEL_REVISION"):
        options["revision"] = os.getenv("MODEL_REVISION") or HUB_REVISION

    logging.getLogger(__name__).info("Loading classifier from %s", model_path)
    # The serialized fast tokenizer is the checkpoint's vocabulary and post-processor.
    # Its companion config uses a special-token format some AutoTokenizer versions reject.
    if Path(model_path).is_dir():
        tokenizer_file = Path(model_path) / "tokenizer.json"
    else:
        tokenizer_file = hf_hub_download(
            model_path, "tokenizer.json", revision=options.get("revision")
        )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_file),
        bos_token="<s>",
        eos_token="</s>",
        cls_token="<s>",
        sep_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        mask_token="<mask>",
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, use_safetensors=True, **options
    )
    model_vocab_size = model.get_input_embeddings().num_embeddings
    if max(tokenizer.get_vocab().values()) >= model_vocab_size:
        raise ValueError("Tokenizer can emit IDs outside the model's embedding table")
    labels = model.config.id2label
    if set(labels) != set(range(len(LABEL_DESCRIPTIONS))) or set(labels.values()) != set(
        LABEL_DESCRIPTIONS
    ):
        raise ValueError("Model labels are incompatible with Thai Bias Lab")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    def predict(text):
        inputs = tokenizer(text, truncation=True, max_length=128, padding="max_length", return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            scores = model(**inputs).logits.softmax(dim=-1)[0].tolist()

        by_label = {label: scores[index] for index, label in labels.items()}
        label = max(by_label, key=by_label.__getitem__)
        return {
            "predicted_label": label,
            "confidence": round(by_label[label], 4),
            "description": LABEL_DESCRIPTIONS[label],
            "all_scores": by_label,
            "input_text": text,
        }

    return predict, str(device)


def create_app(predictor=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 128 * 1024
    predict, device = load_predictor() if predictor is None else (predictor, "test")

    @app.get("/")
    def index():
        return render_template("index.html", max_text_length=MAX_TEXT_LENGTH)

    @app.post("/api/predict")
    def api_predict():
        if not request.is_json:
            return jsonify(error="Expected a JSON request."), 415

        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not isinstance(data.get("text"), str):
            return jsonify(error="Provide text as a JSON string."), 400

        text = data["text"].strip()
        if not text or len(text) > MAX_TEXT_LENGTH:
            return jsonify(error=f"Enter between 1 and {MAX_TEXT_LENGTH} characters."), 400

        try:
            response = jsonify(predict(text))
        except Exception:
            app.logger.exception("Classifier inference failed")
            return jsonify(error="The classifier could not complete this request."), 500

        response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(413)
    def payload_too_large(_error):
        return jsonify(error="Request body is too large."), 413

    @app.get("/api/health")
    def health_check():
        return jsonify(status="ok", model=MODEL_NAME, device=device)

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.getenv("PORT", "6000")))
