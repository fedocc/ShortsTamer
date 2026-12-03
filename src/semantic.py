from collections import defaultdict
from itertools import islice


class DenseIndex:
    def __init__(self, texts, size, array_path, model_name, batch_size=128, *, model=None):
        import numpy as np

        if size < 1 or batch_size < 1:
            raise ValueError("corpus size and batch size must be positive")
        self.np = np
        if model is None:
            from .models import load_encoder
            model = load_encoder(str(model_name), device="cpu")
        self.model = model
        self.array_path = array_path

        source = iter(texts)
        first = list(islice(source, min(size, batch_size)))
        if not first:
            raise ValueError("corpus size does not match the text stream")
        vectors = self._encode(first)
        self.shape = (size, vectors.shape[1])
        stored = np.memmap(array_path, dtype=np.float32, mode="w+", shape=self.shape)
        count = len(first)
        stored[:count] = vectors
        while count < size:
            batch = list(islice(source, min(size - count, batch_size)))
            if not batch:
                raise ValueError("corpus size does not match the text stream")
            stored[count:count + len(batch)] = self._encode(batch)
            count += len(batch)
        if next(source, None) is not None:
            raise ValueError("corpus size does not match the text stream")
        stored.flush()

    @classmethod
    def restore(cls, model, path, shape):
        import numpy as np
        index = cls.__new__(cls)
        index.np = np
        index.model = model
        index.array_path = path
        index.shape = shape
        return index

    def _encode(self, texts, query=False):
        encode = getattr(self.model, "encode_query", self.model.encode) if query else self.model.encode
        vectors = encode(texts, normalize_embeddings=True, show_progress_bar=False)
        vectors = self.np.asarray(vectors, dtype=self.np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts) or not vectors.shape[1]:
            raise ValueError("encoder returned invalid dimensions")
        if hasattr(self, "shape") and vectors.shape[1] != self.shape[1]:
            raise ValueError("query and document embedding sizes must match")
        if not self.np.isfinite(vectors).all():
            raise ValueError("encoder returned invalid vectors")
        return vectors

    def embed(self, query):
        return self._encode([query], query=True)[0]

    def search(self, vector, limit):
        np = self.np
        limit = min(limit, self.shape[0])
        if limit < 1:
            return []
        stored = np.memmap(self.array_path, dtype=np.float32, mode="r", shape=self.shape)
        # Accelerate can set spurious IEEE flags. Check the actual result.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            scores = stored @ vector
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite similarity in dense search")
        cutoff = len(scores) - limit
        threshold = np.partition(scores, cutoff)[cutoff]
        higher = np.flatnonzero(scores > threshold)
        ties = np.flatnonzero(scores == threshold)[:limit - len(higher)]
        positions = np.concatenate((higher, ties))
        order = positions[np.lexsort((positions, -scores[positions]))]
        return [(int(position), float(scores[position])) for position in order]


def fuse(lexical, dense, limit):
    scores = defaultdict(float)
    for ranking in (lexical, dense):
        positions = dict.fromkeys(position for position, _ in ranking)
        for rank, position in enumerate(positions, 1):
            scores[position] += 1 / (60 + rank)
    return sorted(scores.items(), key=lambda row: (-row[1], row[0]))[:max(limit, 0)]
