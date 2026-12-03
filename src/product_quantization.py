"""Product quantization of observed search vectors. No FAISS or library search."""
import numpy as np


def projection(sample, retain=.95, block=32):
    """Minimum principal dimension at a variance budget, rounded up to whole subspaces."""
    if sample.ndim != 2 or len(sample) < 2 or not 0 < retain <= 1 or block < 1 or sample.shape[1] % block:
        raise ValueError("Check sample size, variance and dimension divisibility")
    mean = sample.mean(axis=0, dtype=np.float64)
    x = sample - mean
    with np.errstate(all="ignore"):
        eigenvalues, basis = np.linalg.eigh((x.T @ x) / (len(sample) - 1))
    eigenvalues = np.maximum(eigenvalues[::-1], 0)
    if not np.isfinite(eigenvalues).all() or eigenvalues.sum() <= 0:
        raise ValueError("PCA needs finite nonconstant features")
    fraction = np.cumsum(eigenvalues / eigenvalues.sum())
    fraction[-1] = 1.
    raw = int(np.searchsorted(fraction, retain)) + 1
    dim = min(len(fraction), ((raw + block - 1) // block) * block)
    rotation = basis[:, ::-1][:, :dim].copy()
    # Eigenvectors have an arbitrary sign. Orient by the largest coefficient.
    pivots = np.abs(rotation).argmax(axis=0)
    rotation *= np.sign(rotation[pivots, np.arange(dim)])
    info = dict(requested_variance=retain, min_dimensions=raw, dimensions=dim,
                variance=float(fraction[dim - 1]), sample_rows=len(sample),
                components_at={str(t): int(np.searchsorted(fraction, t)) + 1 for t in (.5, .9, .95, .99)},
                mean_norm=float(np.linalg.norm(mean)), top_variance=float(fraction[0]))
    return mean.astype(np.float32), rotation.astype(np.float32), info


def _unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def geometry(sample, mean, seed):
    rng = np.random.default_rng(seed)
    n = len(sample)
    a = rng.integers(0, n, size=10_000)
    b = (a + rng.integers(1, n, size=len(a))) % n
    result = {}
    for key, matrix in (("cosine", sample), ("centered_cosine", sample - mean)):
        vectors = _unit(matrix)
        values = np.einsum("nd,nd->n", vectors[a], vectors[b])
        result[key] = dict(mean=float(values.mean()), std=float(values.std()), pairs=len(a))
    return result


class ProductQuantizer:
    """One unsigned byte per subspace. Inner-product ADC with an unquantized query."""

    def __init__(self, vectors, seed=20260605, subspaces=32, centers=256, sample_size=10000, retain=.95):
        from sklearn.cluster import KMeans

        if not 2 <= centers <= min(256, len(vectors), sample_size):
            raise ValueError("Need 2..256 centers and at least that many training rows")
        indices = np.random.default_rng(seed).choice(len(vectors), min(sample_size, len(vectors)), replace=False)
        sample = np.asarray(vectors[indices], dtype=np.float32)
        self.mean, self.rotation, self.info = projection(sample, retain, subspaces)
        self.info.update(geometry(sample, self.mean, seed))
        self.info.update(subspaces=subspaces, centroids_per_subspace=centers)
        self.width = self.rotation.shape[1] // subspaces
        self.books = np.empty((subspaces, centers, self.width), dtype=np.float32)
        self.codes = np.empty((len(vectors), subspaces), dtype=np.uint8)
        # Interleave components so one subspace does not take all large eigenvalues.
        self.rotation = np.ascontiguousarray(self.rotation.reshape(len(self.mean), self.width, subspaces)
                                              .transpose(0, 2, 1).reshape(len(self.mean), -1))
        projected = self.project(sample)
        for part in range(subspaces):
            with np.errstate(all="ignore"):
                km = KMeans(n_clusters=centers, random_state=seed + part, n_init=1, max_iter=25)
                self.books[part] = km.fit(projected[:, part, :]).cluster_centers_
        if not np.isfinite(self.books).all():
            raise ValueError("Invalid product codebooks")
        norms = (self.books * self.books).sum(axis=2)
        for start in range(0, len(vectors), 4096):
            block = self.project(vectors[start:start + 4096])
            for part in range(subspaces):
                with np.errstate(all="ignore"):
                    scores = 2 * (block[:, part, :] @ self.books[part].T) - norms[part]
                if not np.isfinite(scores).all():
                    raise ValueError("Invalid code assignment")
                self.codes[start:start + len(block), part] = scores.argmax(axis=1)
        self.index_bytes = sum(x.nbytes for x in (self.mean, self.rotation, self.books, self.codes))

    def project(self, vectors):
        with np.errstate(all="ignore"):
            result = (vectors - self.mean) @ self.rotation
        if not np.isfinite(result).all():
            raise ValueError("Non-finite training vectors")
        return result.reshape(len(vectors), -1, self.width)

    def approximate_scores(self, vector, ids=None):
        with np.errstate(all="ignore"):
            projected = (vector @ self.rotation).reshape(-1, self.width)
        # q·x ≈ q·mean + sum_j (q·R)_j · centroid[j, code_j(x)]
        table = np.einsum("mkw,mw->mk", self.books, projected)
        codes = self.codes if ids is None else self.codes[ids]
        offset = np.dot(self.mean, vector)
        scores = np.full(len(codes), offset, dtype=np.float32)
        for j in range(len(table)):
            scores += table[j, codes[:, j]]
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite approximate scores")
        return scores

    def search(self, vector, limit, ids=None):
        from .scene_rank import top
        mapping = None if ids is None else np.sort(ids)
        if mapping is not None and (np.any(mapping < 0) or np.any(mapping >= len(self.codes))):
            raise ValueError("Candidate outside the PQ index")
        scores = self.approximate_scores(vector, mapping)
        return [(int(i if mapping is None else mapping[i]), float(scores[i])) for i in top(scores, limit)]


def ivf_candidates(index, vector, probes):
    if not 1 <= probes <= len(index.centers):
        raise ValueError("Invalid number of scanned coarse cells")
    with np.errstate(all="ignore"):
        scores = 2 * (index.centers @ vector) - index.center_norms
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite coarse scores")
    cells = np.argsort(-scores, kind="stable")[:probes]
    return np.concatenate([index.postings[index.offsets[c]:index.offsets[c + 1]] for c in cells])
