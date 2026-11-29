"""
RAG knowledge base over the USDA SR Legacy nutrition

Layers
------
Embedder          text -> vector (pluggable; offline char n-gram by default)
VectorIndex       vectors + metadata, cosine search, save/load to disk
USDAKnowledgeBase builds the index from the CSV tables, exact lookup by fdc_id,
                  and semantic search() for free-text queries
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# USDA SR Legacy nutrient ids (per 100 g of food)
ENERGY_ID = 1008
PROTEIN_ID = 1003
CARBS_ID = 1005
FAT_ID = 1004
FIBER_ID = 1079  # "Fiber, total dietary"


class Embedder:
    """Maps strings to fixed-length vectors suitable for cosine search."""

    def fit(self, corpus: list[str]) -> "Embedder":
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class CharNGramEmbedder(Embedder):
    # Deterministic, offline character n-gram TF-IDF embedder

    def __init__(self, ngram_range=(2, 3), vocab_size=30000, pad=True):
        self.ngram_range = tuple(ngram_range)
        self.vocab_size = vocab_size
        self.pad = pad
        self.vocab_: list[str] = []
        self.idf_: np.ndarray = np.empty(0, dtype=np.float32)

    def _grams(self, text: str):
        s = f" {text.lower().strip()} " if self.pad else text.lower().strip()
        for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
            for i in range(len(s) - n + 1):
                yield s[i:i + n]

    def fit(self, corpus: list[str]) -> "CharNGramEmbedder":
        doc_freq: Counter = Counter()
        for text in corpus:
            for gram in set(self._grams(text)):
                doc_freq[gram] += 1
        self.vocab_ = [g for g, _ in doc_freq.most_common(self.vocab_size)]
        n = len(corpus)
        self.idf_ = np.array(
            [math.log((n + 1) / (doc_freq[g] + 1)) + 1.0 for g in self.vocab_],
            dtype=np.float32,
        )
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self.vocab_:
            raise RuntimeError("CharNGramEmbedder.fit() must be called before embed()")
        index = {g: i for i, g in enumerate(self.vocab_)}
        rows = np.zeros((len(texts), len(self.vocab_)), dtype=np.float32)
        for r, text in enumerate(texts):
            tf: Counter = Counter(self._grams(text))
            for gram, count in tf.items():
                j = index.get(gram)
                if j is not None:
                    rows[r, j] = (1.0 + math.log(count)) * self.idf_[j]
            norm = float(np.linalg.norm(rows[r]))
            if norm > 0:
                rows[r] /= norm
        return rows


class SentenceTransformerEmbedder(Embedder):
    # Optional dense embedder; requires `pip install sentence-transformers`

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed; use CharNGramEmbedder "
                "or run: pip install sentence-transformers"
            ) from exc
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )


class VectorIndex:
    # Vectors + metadata with cosine search and on-disk persistence
    def __init__(self, meta: list[dict], vectors: np.ndarray):
        if len(meta) != len(vectors):
            raise ValueError(
                f"meta/vector length mismatch: {len(meta)} vs {len(vectors)}"
            )
        self.meta = list(meta)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.vectors = self.vectors / norms

    def search(self, query: str, k: int = 5,
               embedder: Optional[Embedder] = None) -> list[dict]:
        if embedder is None:
            raise ValueError("embedder is required to encode the query")
        q = embedder.embed([query])[0]
        scores = self.vectors @ q
        order = np.argsort(-scores)[: max(1, k)]
        return [
            {
                "fdc_id": self.meta[i]["fdc_id"],
                "description": self.meta[i]["description"],
                "score": float(scores[i]),
            }
            for i in order
        ]

    def save(self, directory) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        with open(directory / "meta.json", "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False)

    @classmethod
    def load(cls, directory) -> "VectorIndex":
        directory = Path(directory)
        vectors = np.load(directory / "vectors.npy")
        with open(directory / "meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        return cls(meta, vectors)


class USDAKnowledgeBase:
    # Retrieval over the USDA SR Legacy food + nutrient CSVs

    def __init__(self, index: VectorIndex, nutrients_by_fdc: dict):
        self.index = index
        self.nutrients_by_fdc = nutrients_by_fdc
        self._desc_by_fdc = {m["fdc_id"]: m["description"] for m in index.meta}
        self._embedder: Optional[Embedder] = None

    # build / persist
    @classmethod
    def build(cls, food_csv, food_nutrient_csv, nutrient_csv,
              embedder: Optional[Embedder] = None,
              save_dir=None) -> "USDAKnowledgeBase":
        embedder = embedder or CharNGramEmbedder()

        food = pd.read_csv(food_csv)
        fn = pd.read_csv(food_nutrient_csv)
        nut = pd.read_csv(nutrient_csv)

        fn["amount"] = pd.to_numeric(fn["amount"], errors="coerce").fillna(0.0)
        name_map = dict(zip(nut["id"], nut["name"]))
        unit_map = dict(zip(nut["id"], nut["unit_name"]))

        nutrients_by_fdc: dict = {}
        for fdc, nid, amount in zip(fn["fdc_id"], fn["nutrient_id"], fn["amount"]):
            fdc, nid = int(fdc), int(nid)
            nutrients_by_fdc.setdefault(fdc, {})[nid] = {
                "name": str(name_map.get(nid, nid)),
                "unit": str(unit_map.get(nid, "")),
                "amount": float(amount),
            }

        descriptions = food["description"].astype(str).str.strip()
        meta = [
            {"fdc_id": int(f), "description": d}
            for f, d in zip(food["fdc_id"], descriptions)
            if d
        ]
        corpus = [m["description"] for m in meta]

        embedder.fit(corpus)
        vectors = embedder.embed(corpus)
        kb = cls(VectorIndex(meta, vectors), nutrients_by_fdc)
        kb._embedder = embedder

        if save_dir is not None:
            kb.save(save_dir)
        return kb

    def save(self, directory) -> None:
        directory = Path(directory)
        self.index.save(directory)
        with open(directory / "nutrients.json", "w", encoding="utf-8") as f:
            json.dump(
                {str(k): v for k, v in self.nutrients_by_fdc.items()},
                f,
                ensure_ascii=False,
            )
        with open(directory / "embedder.json", "w", encoding="utf-8") as f:
            json.dump(self._embedder_config(), f, ensure_ascii=False)

    def _embedder_config(self) -> dict:
        e = self._embedder
        if isinstance(e, CharNGramEmbedder):
            return {
                "kind": "char_ngram",
                "ngram_range": list(e.ngram_range),
                "vocab": e.vocab_,
                "idf": e.idf_.tolist(),
            }
        if isinstance(e, SentenceTransformerEmbedder):
            return {"kind": "sentence_transformer", "model": e.model_name}
        return {"kind": "char_ngram", "ngram_range": [2, 3], "vocab": [], "idf": []}

    @classmethod
    def load(cls, directory) -> "USDAKnowledgeBase":
        directory = Path(directory)
        index = VectorIndex.load(directory)

        with open(directory / "nutrients.json", encoding="utf-8") as f:
            raw_nutrients = json.load(f)
        nutrients_by_fdc = {
            int(fdc): {int(nid): v for nid, v in rec.items()}
            for fdc, rec in raw_nutrients.items()
        }

        with open(directory / "embedder.json", encoding="utf-8") as f:
            cfg = json.load(f)
        if cfg.get("kind") == "sentence_transformer":
            embedder: Embedder = SentenceTransformerEmbedder(
                cfg.get("model", "all-MiniLM-L6-v2")
            )
        else:
            embedder = CharNGramEmbedder(tuple(cfg.get("ngram_range", [2, 3])))
            embedder.vocab_ = cfg.get("vocab", [])
            embedder.idf_ = np.asarray(cfg.get("idf", []), dtype=np.float32)

        kb = cls(index, nutrients_by_fdc)
        kb._embedder = embedder
        return kb

    # retrieval
    def search(self, query: str, k: int = 5) -> list[dict]:
        if self._embedder is None:
            raise RuntimeError("USDAKnowledgeBase has no embedder (build or load it)")
        q = query.lower().strip()
        hits = self.index.search(query, max(k * 4, 20), self._embedder)
        for h in hits:
            desc = h["description"].lower()
            bonus = 0.0
            if q and q in desc:
                bonus += 0.2
            if q and desc.startswith(q):
                bonus += 0.3
            h["score"] += bonus
        hits.sort(key=lambda h: h["score"], reverse=True)
        return [
            self._record(h["fdc_id"], h["description"], h["score"])
            for h in hits[:k]
        ]

    def lookup(self, fdc_id) -> Optional[dict]:
        desc = self._desc_by_fdc.get(fdc_id)
        if desc is None:
            return None
        return self._record(fdc_id, desc)

    def _record(self, fdc_id, description, score=None) -> dict:
        rec = {
            "fdc_id": fdc_id,
            "description": description,
            "nutrients": self.nutrients_by_fdc.get(fdc_id, {}),
        }
        if score is not None:
            rec["score"] = score
        return rec

    @staticmethod
    def nutrient_per_100g(record: dict, nutrient_id: int) -> Optional[float]:
        entry = record.get("nutrients", {}).get(nutrient_id)
        return float(entry["amount"]) if entry else None

    def __len__(self) -> int:
        return len(self.index.meta)
