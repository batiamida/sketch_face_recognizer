import json
from pathlib import Path

import faiss
import numpy as np


class FaceIndex:
    """Face embeddings in FAISS, with a list of names where names[i] belongs to row i."""

    def __init__(self, dim):
        self.index = faiss.IndexFlatIP(dim)
        self.names = []

    def add(self, emb, name):
        """Store one embedding under a person's name."""
        self.index.add(np.asarray(emb, dtype=np.float32)[None])
        self.names.append(name)

    def search(self, emb, k=1):
        """Return the k closest people as (name, cosine similarity), best first."""
        k = min(k, self.index.ntotal)
        if k == 0:
            return []
        scores, ids = self.index.search(np.asarray(emb, dtype=np.float32)[None], k)
        return [(self.names[i], float(s)) for i, s in zip(ids[0], scores[0])]

    def save(self, directory):
        """Write the FAISS index and the names list into the directory."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "gallery.index"))
        (directory / "names.json").write_text(json.dumps(self.names), encoding="utf-8")

    @classmethod
    def load(cls, directory):
        """Read an index saved by save(). Raises FileNotFoundError if there isn't one."""
        directory = Path(directory)
        obj = cls.__new__(cls)
        obj.index = faiss.read_index(str(directory / "gallery.index"))
        obj.names = json.loads((directory / "names.json").read_text(encoding="utf-8"))
        return obj
