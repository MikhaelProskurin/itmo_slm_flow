"""Trained routing policy: a CatBoost model scores how much the large model would help per extra dollar.

Inputs (one feature row per request, computed from the query and its documents only):
    - X1: static text features (lengths, word overlap, BM25), tiktoken ``o200k_base`` token counts.
    - X2: similarity features from a small local encoder (``BAAI/bge-small-en-v1.5``, CLS pooling).
    - the task name (reranking, context compression, question answering).

The model is trained by ``scripts/train_boosting_router.py`` on ``generated/routing/oracle_routing.parquet``.
"""

import asyncio
import json
import math
import re
import threading
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import tiktoken

from core.router.features import TFeatureVector
from core.tasks import RAGTask

DEFAULT_ARTIFACTS_DIR = Path("generated/routing")
STOPWORDS = frozenset(
    "a an the of to in on for and or is are was were be been by with as at from that this it its which what how why "
    "when who whom whose do does did can could should would will not no".split()
)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _stats(prefix: str, values) -> dict[str, float]:
    """Return max / mean / min / std and the gap between the two largest values."""
    a = np.sort(np.asarray(values, dtype=float))[::-1]
    return {
        f"{prefix}_max": a[0],
        f"{prefix}_mean": a.mean(),
        f"{prefix}_min": a[-1],
        f"{prefix}_std": a.std(),
        f"{prefix}_gap12": a[0] - a[1] if len(a) > 1 else 0.0,
    }


def _bm25(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """Okapi BM25 score of every document for the query's content words, IDF over the request's own documents."""
    docs = [_words(d) for d in documents]
    n_docs = len(docs)
    avg_len = sum(map(len, docs)) / max(n_docs, 1) or 1
    terms = [w for w in set(_words(query)) if w not in STOPWORDS]
    doc_sets = [set(d) for d in docs]
    scores = []
    for d in docs:
        tf = Counter(d)
        score = 0.0
        for w in terms:
            f = tf.get(w, 0)
            if f:
                n_w = sum(w in s for s in doc_sets)
                idf = math.log(1 + (n_docs - n_w + 0.5) / (n_w + 0.5))
                score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avg_len))
        scores.append(score)
    return np.array(scores)


class BoostingFeatureExtractor:
    """Computes the X1 + X2 feature row used by ``BoostingRoutingPolicy``.

    Args:
        encoder_name: Hugging Face id of the local sentence encoder (X2).
        query_instruction: Prefix added to the query before encoding (bge v1.5 retrieval instruction).
        max_length: Max tokens per text for the encoder.
        device: ``"cpu"``, ``"cuda"`` or ``None`` (CUDA if available).
        tokenizer: tiktoken encoding used for token counts (X1).
    """

    def __init__(
        self,
        encoder_name: str = "BAAI/bge-small-en-v1.5",
        query_instruction: str = "Represent this sentence for searching relevant passages: ",
        max_length: int = 512,
        device: str | None = None,
        tokenizer: str = "o200k_base",
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.query_instruction = query_instruction
        self.max_length = max_length
        self.encoder_tokenizer = AutoTokenizer.from_pretrained(encoder_name)
        self.encoder = AutoModel.from_pretrained(encoder_name).eval().to(self.device)
        self.tokenizer = tiktoken.get_encoding(tokenizer)
        self._lock = threading.Lock()

    def static_features(self, query: str, documents: list[str]) -> dict[str, float]:
        """X1: query and document statistics, word overlap and BM25."""
        query_words = _words(query)
        query_content = {w for w in query_words if w not in STOPWORDS}
        doc_tokens = [len(self.tokenizer.encode(d)) for d in documents]
        overlap = [len(query_content & set(_words(d))) / max(len(query_content), 1) for d in documents]
        return {
            "n_docs": len(documents),
            "q_tokens": len(self.tokenizer.encode(query)),
            "q_words": len(query_words),
            "q_ttr": len(set(query_words)) / max(len(query_words), 1),
            "q_digits": sum(ch.isdigit() for ch in query),
            "q_avg_word_len": np.mean([len(w) for w in query_words]) if query_words else 0,
            "q_questions": query.count("?"),
            "ctx_tokens": sum(doc_tokens),
            "doc_tok_mean": np.mean(doc_tokens),
            "doc_tok_max": max(doc_tokens),
            "doc_tok_std": np.std(doc_tokens),
            **_stats("lex", overlap),
            **_stats("bm25", _bm25(query, documents)),
        }

    def encoder_features(self, query: str, documents: list[str]) -> dict[str, float]:
        """X2: query-document and document-document cosine similarities from the local encoder."""
        texts = [self.query_instruction + query] + list(documents)
        with self._lock, self._torch.no_grad():
            batch = self.encoder_tokenizer(
                texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
            ).to(self.device)
            cls = self.encoder(**batch).last_hidden_state[:, 0]
            emb = self._torch.nn.functional.normalize(cls, dim=-1).cpu().numpy()
        q, d = emb[0], emb[1:]
        cos = np.sort(d @ q)[::-1]
        dd = d @ d.T
        upper = np.triu_indices(len(documents), 1)
        return {
            "cosL_max": cos[0],
            "cosL_mean": cos.mean(),
            "cosL_min": cos[-1],
            "cosL_std": cos.std(),
            "cosL_gap12": cos[0] - cos[1] if len(cos) > 1 else 0,
            "cosL_n_above_06": int((cos > 0.6).sum()),
            "docdocL_cos_mean": float(dd[upper].mean()) if len(documents) > 1 else 1.0,
        }

    def extract(self, task_name: str, query: str, documents: list[str]) -> dict[str, float | str]:
        """Return the full feature row (X1 + X2 + task) for one request."""
        documents = [str(d) for d in documents]
        return {**self.static_features(query, documents), **self.encoder_features(query, documents), "task": task_name}


class BoostingRoutingPolicy:
    """Routes to the LLM when the CatBoost score (expected quality gain per extra dollar) reaches a threshold.

    One model serves all tasks: register the same instance for every task name in ``LMRouter.routing_policies``.

    Args:
        model_path: Trained CatBoost model (``.cbm``).
        config_path: JSON written by the training script (feature order, per-task extra cost, thresholds).
        goal: Name of a threshold in the config, e.g. ``"quality_95"`` (cheapest threshold that kept 95% of
            always-LLM quality on the training data, out-of-fold).
        threshold: Explicit threshold; overrides ``goal``.
        extractor: Feature extractor; built from the config's encoder settings if not given.
    """

    def __init__(
        self,
        model_path: str | Path,
        config_path: str | Path,
        goal: str = "quality_95",
        threshold: float | None = None,
        extractor: BoostingFeatureExtractor | None = None,
    ) -> None:
        from catboost import CatBoostRegressor

        self.config = json.loads(Path(config_path).read_text())
        self.model = CatBoostRegressor()
        self.model.load_model(str(model_path))
        self.features: list[str] = self.config["features"]
        self.extra_cost: dict[str, float] = self.config["extra_cost_per_task"]
        self.threshold = threshold if threshold is not None else self.config["thresholds"][goal]
        self.extractor = extractor or BoostingFeatureExtractor(**self.config["encoder"])

    @classmethod
    def from_dir(cls, path: str | Path = DEFAULT_ARTIFACTS_DIR, **kwargs) -> "BoostingRoutingPolicy":
        """Load ``boosting_router.cbm`` and ``boosting_router.json`` from ``path``."""
        path = Path(path)
        return cls(path / "boosting_router.cbm", path / "boosting_router.json", **kwargs)

    def score(self, task_instance: RAGTask) -> float:
        """Predicted quality gain of the LLM over the SLM, per extra dollar (higher = route to the LLM)."""
        row = self.extractor.extract(task_instance.name, task_instance.query, task_instance.documents)
        gain = self.model.predict(pd.DataFrame([row])[self.features])[0]
        return float(gain / self.extra_cost[task_instance.name])

    async def call_large_model(self, fvector: TFeatureVector, task_instance: RAGTask) -> bool:
        """Return ``True`` if the score reaches the threshold. ``fvector`` is not used."""
        return await asyncio.to_thread(self.score, task_instance) >= self.threshold
