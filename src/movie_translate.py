"""Optional, local Russian-to-English query expansion with OPUS-MT. No external API."""
import json
from pathlib import Path
import re

import numpy as np

MODEL = Path("models/opus-ru-en")
BASE = "https://huggingface.co/Xenova/opus-mt-ru-en/resolve/afe8c6c738ec81b6d033fd8f44f9678a639a7c67/"
FILES = {
    "tokenizer.json": "981cd3d9fef6bb4dda8082afda716b65deb6717cb3ef35ac0b57002c09dec2bb",
    "config.json": "60dc7d0906dbe42a1d740cdd7e84ce1534685b81fbe16005a0301adac69086ce",
    "onnx/encoder_model_quantized.onnx": "c10df0466540534bb70c4402d539c349b8bfa9968184cad89f51408cf13e7eb7",
    "onnx/decoder_model_merged_quantized.onnx": "25e7ff97b201bce64ab9c39749761d657b70b8602bcbc1ce01c67f713e90ffdf",
}


def prepare(folder=MODEL):
    from scripts.download_models import obtain
    for name, digest in FILES.items():
        obtain(folder / Path(name).name, BASE + name, digest)


def needs_translation(text):
    return len(text) <= 1200 and len(re.findall("[А-Яа-яЁё]", text)) >= max(4, len(re.findall("[A-Za-z]", text)))


class RussianQuery:
    def __init__(self, folder=MODEL):
        import onnxruntime as rt
        from tokenizers import Tokenizer
        prepare(folder)
        config = json.loads((folder / "config.json").read_bytes())
        self.start = config["decoder_start_token_id"]
        self.end = config["eos_token_id"]
        data = json.loads((folder / "tokenizer.json").read_bytes())
        # The pinned Transformers.js export has a null precompiled map and assigns unknowns
        # to a comma. Use Unicode NFKC and the actual <unk> entry before passing it to tokenizers.
        data["normalizer"] = {"type": "NFKC"}
        data["model"]["unk_id"] = next(i for i, pair in enumerate(data["model"]["vocab"]) if pair[0] == "<unk>")
        self.tokenizer = Tokenizer.from_str(json.dumps(data))
        if self.tokenizer.token_to_id("<pad>") != self.start or self.tokenizer.token_to_id("</s>") != self.end:
            raise ValueError("OPUS vocabulary mismatch")
        options = rt.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1

        def session(name):
            return rt.InferenceSession(str(folder / name), sess_options=options, providers=["CPUExecutionProvider"])

        self.encoder = session("encoder_model_quantized.onnx")
        self.decoder = session("decoder_model_merged_quantized.onnx")
        self.outputs = [v.name for v in self.decoder.get_outputs()]
        self.keys = [v.name for v in self.decoder.get_inputs() if v.name.startswith("past_key_values.")]

    def translate(self, text):
        """Translate at sentence boundaries, preserving all-or-nothing fallback for long input."""
        if not needs_translation(text):
            return ""
        parts = re.split(r"(?<=[.!?…])\s+", text.strip())
        if len(parts) > 8 or len(self.tokenizer.encode(text).ids) > 192:
            return ""
        output = [self._sentence(part) if re.search("[А-Яа-яЁё]", part) else part for part in parts]
        return " ".join(output) if all(output) else ""

    def _sentence(self, text):
        tokens = self.tokenizer.encode(text).ids
        if not 2 <= len(tokens) <= 192:
            return ""
        ids = np.asarray([tokens], dtype=np.int64)
        mask = np.ones_like(ids)
        hidden, = self.encoder.run(None, {"input_ids": ids, "attention_mask": mask})
        inputs = {k: np.empty((1, 8, 0, 64), dtype=np.float32) for k in self.keys}
        inputs.update(encoder_hidden_states=hidden, encoder_attention_mask=mask)
        decoded, token = [], self.start
        for step in range(min(224, 2 * len(tokens) + 12)):
            inputs.update(input_ids=np.asarray([[token]], dtype=np.int64), use_cache_branch=np.asarray([step > 0]))
            result = dict(zip(self.outputs, self.decoder.run(None, inputs), strict=True))
            scores = result["logits"][0, -1]
            scores[self.start] = -np.inf
            token = int(np.argmax(scores))
            if token == self.end:
                return self.tokenizer.decode(decoded, skip_special_tokens=True).strip()
            decoded.append(token)
            for key in self.keys:
                if not step or ".decoder." in key:
                    inputs[key] = result[key.replace("past_key_values.", "present.")]
        return ""


def expanded_live(index, text, model, translator, limit=3):
    """Keep the original E5 evidence. Use the translation to add word hits and a second E5 view."""
    if model.get("version") == 3:
        return index.expanded(text, model, translator, limit)
    from .movie_rank import DENSE, LEX, MovieEvidence, ordering
    translation = translator.translate(text) if translator else ""
    if not translation:
        return (*index.live(text, model, limit=limit), "")
    raw = index.evidence(text)
    other = index.evidence(translation)
    values = raw.values.copy()
    for k in LEX:
        # A rare Cyrillic stopword in a translated title must not beat a match to the plot.
        values[k] = other.values[k] if np.any(other.values[k]) else raw.values[k]
    for k in DENSE:
        values[k] = (raw.values[k] + other.values[k]) * .5
    ev = MovieEvidence(values, (raw.similarities + other.similarities) * .5, raw.parts, {})

    def run(method, evidence):
        order = ordering(evidence.values, method, model["models"], limit)
        return index.resolve(evidence, order)
    hits = run(model["selected"], ev)
    comparison = {"bm25": run("enriched", ev), "dense": run("sections", raw),
                  "original": run(model["selected"], raw)}
    return hits, comparison, raw.parts, translation
