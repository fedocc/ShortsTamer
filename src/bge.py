"""Frozen English BGE-small encoder. ONNX returns token vectors, not a pooled representation."""
import numpy as np


INSTRUCTION = "Represent this sentence for searching relevant passages: "


class BGE:
    width = 384

    def __init__(self, path, threads=3):
        from tokenizers import Tokenizer
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(path / "model.onnx"), sess_options=options,
                                          providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")

    def encode(self, texts):
        if not texts:
            return np.empty((0, self.width), dtype=np.float32)
        rows = self.tokenizer.encode_batch(list(texts))
        inputs = {key: np.asarray([getattr(row, field) for row in rows], dtype=np.int64)
                  for key, field in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                     ("token_type_ids", "type_ids"))}
        hidden = self.model.run(["last_hidden_state"], inputs)[0]
        if hidden.shape != (len(rows), inputs["input_ids"].shape[1], self.width):
            raise ValueError("Invalid BGE output shape")
        cls = np.ascontiguousarray(hidden[:, 0], dtype=np.float32)
        return cls / np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-12)
