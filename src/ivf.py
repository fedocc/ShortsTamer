class IVFIndex:
    def __init__(self, dense, clusters, seed=20260605):
        from sklearn.cluster import KMeans

        self.dense = dense
        np = dense.np
        size = dense.shape[0]
        sample_size = min(size, 10_000)
        if not 1 <= clusters <= sample_size:
            raise ValueError(f"IVF clusters must be between 1 and {sample_size}")

        vectors = self._vectors()
        sample = np.random.default_rng(seed).choice(size, sample_size, replace=False)
        model = KMeans(n_clusters=clusters, n_init=3, random_state=seed)
        # macOS Accelerate can raise IEEE flags for finite matrix products.
        # Validate the values immediately after each computation.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            self.centers = model.fit(vectors[sample]).cluster_centers_.astype(np.float32, copy=False)
        if not np.isfinite(self.centers).all() or not np.isfinite(model.inertia_):
            raise ValueError("Non-finite IVF fit")
        self.center_norms = np.einsum("ij,ij->i", self.centers, self.centers)
        assignments = np.empty(size, dtype=np.int32)
        block = min(8192, max(1, 4_194_304 // clusters))
        for start in range(0, size, block):
            stop = min(start + block, size)
            scores = self._dot(vectors[start:stop], self.centers.T)
            scores *= 2
            scores -= self.center_norms
            assignments[start:stop] = scores.argmax(axis=1)

        self.postings = np.argsort(assignments, kind="stable")
        self.offsets = np.empty(clusters + 1, dtype=np.int64)
        self.offsets[0] = 0
        np.cumsum(np.bincount(assignments, minlength=clusters), out=self.offsets[1:])

    def _dot(self, a, b):
        np = self.dense.np
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            scores = a @ b
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite IVF score")
        return scores

    def _vectors(self):
        np = self.dense.np
        return np.memmap(self.dense.array_path, dtype=np.float32, mode="r", shape=self.dense.shape)

    @property
    def index_bytes(self):
        size, width = self.dense.shape
        return size * width * 4 + sum(array.nbytes for array in (
            self.centers, self.center_norms, self.postings, self.offsets,
        ))

    def search(self, vector, limit, probes):
        np = self.dense.np
        if not 1 <= probes <= len(self.centers):
            raise ValueError("IVF probes must be between 1 and the cluster count")
        if limit < 1:
            return [], 0
        centroid_scores = 2 * self._dot(self.centers, vector) - self.center_norms
        clusters = np.argsort(-centroid_scores, kind="stable")[:probes]
        positions = np.concatenate([self.postings[self.offsets[i]:self.offsets[i + 1]] for i in clusters])
        count = len(positions)
        if not count:
            return [], 0

        vectors = self._vectors()
        scores = np.empty(count, dtype=np.float32)
        for start in range(0, count, 8192):
            stop = min(start + 8192, count)
            scores[start:stop] = self._dot(vectors[positions[start:stop]], vector)

        cutoff = count - min(limit, count)
        threshold = np.partition(scores, cutoff)[cutoff]
        higher = np.flatnonzero(scores > threshold)
        ties = np.flatnonzero(scores == threshold)
        ties = ties[np.argsort(positions[ties], kind="stable")[:min(limit, count) - len(higher)]]
        keep = np.concatenate((higher, ties))
        order = keep[np.lexsort((positions[keep], -scores[keep]))]
        return [(int(positions[i]), float(scores[i])) for i in order], count
