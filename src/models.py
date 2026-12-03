"""Small adapters for pinned local ONNX models or existing sentence-transformers."""
from pathlib import Path
import os


class Onnx:
    def __init__(self, path, *, pairs, device):
        if device != "cpu":
            raise ValueError("The bundled ONNX backend runs on CPU. Use --device cpu.")
        import numpy as np
        import onnxruntime as rt
        from tokenizers import Tokenizer
        path = Path(path)
        self.np = np
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tok.enable_truncation(max_length=192 if pairs else 128)
        self.tok.enable_padding(pad_id=self.tok.token_to_id("<pad>"), pad_token="<pad>")
        options = rt.SessionOptions()
        options.intra_op_num_threads = max(1, int(os.environ.get("SHORTSTAMER_THREADS", "4")))
        options.inter_op_num_threads = 1
        self.model = rt.InferenceSession(str(path / "model.onnx"), sess_options=options,
                                         providers=["CPUExecutionProvider"])
        self.names = {x.name for x in self.model.get_inputs()}
        self.output = "logits" if pairs else "last_hidden_state"
        if self.output not in {x.name for x in self.model.get_outputs()}:
            raise ValueError(f"{path} lacks the expected ONNX output {self.output}")
        self.n = 12 if pairs else 32

    def _run(self, examples):
        np = self.np
        outputs = []
        for off in range(0, len(examples), self.n):
            pieces = self.tok.encode_batch(examples[off:off+self.n])
            mask = np.array([x.attention_mask for x in pieces], dtype=np.int64)
            fields = {"input_ids": np.array([x.ids for x in pieces], dtype=np.int64),
                      "attention_mask": mask, "token_type_ids": np.zeros_like(mask)}
            values, = self.model.run([self.output], {k: fields[k] for k in self.names})
            if self.output == "logits":
                if values.shape != (len(pieces), 1):
                    raise ValueError("The cross-encoder must emit a scalar per pair")
                outputs.append(values[:, 0])
            else:
                weights = mask.astype(np.float32)
                embeddings = np.einsum("ntd,nt->nd", values, weights)
                embeddings /= weights.sum(axis=1, keepdims=True).clip(min=1)
                embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True).clip(min=1e-12)
                outputs.append(embeddings)
        result = np.concatenate(outputs)
        if not np.isfinite(result).all():
            raise ValueError("Model produced a non-finite score")
        return result

    def encode(self, texts, **kwargs):
        return self._run(texts)

    def predict(self, pairs, **kwargs):
        return self._run(pairs)


def load_encoder(name, device="cpu"):
    if (Path(name) / "model.onnx").is_file():
        return Onnx(name, pairs=False, device=device)
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(name), device=device, trust_remote_code=False)


def load_reranker(name, device="cpu"):
    if (Path(name) / "model.onnx").is_file():
        return Onnx(name, pairs=True, device=device)
    from sentence_transformers import CrossEncoder
    return CrossEncoder(str(name), device=device, trust_remote_code=False)
