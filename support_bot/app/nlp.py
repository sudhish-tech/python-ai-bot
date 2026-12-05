"""NLP engine: text preprocessing (NLTK) + intent matching.

Two interchangeable backends score a user message against the example
utterances of every intent in data/faq.json:

* ``tfidf``        - NLTK stemming + TF-IDF (word 1-2 grams) cosine similarity.
                     Fast, offline, no model download. Default.
* ``transformers`` - sentence embeddings from a Hugging Face model
                     (default: sentence-transformers/all-MiniLM-L6-v2)
                     with mean pooling + cosine similarity.

Select with the CHATBOT_BACKEND env var. If the transformer model cannot be
loaded (no network, no torch) the engine logs a warning and falls back to tfidf.
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer

log = logging.getLogger("chatbot.nlp")

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "faq.json"

# Small built-in stopword list so no NLTK corpus download is needed.
# Generic filler that caused false matches on out-of-scope text ("what", "how", "not", "today")
# is dropped; more specific question words (when, where, why, who) are kept.
STOPWORDS = frozenset(
    """a an the is are was were be been am do does did to of in on at for with by
    from as this that these those i me my we our you your it its can could would
    should will shall may might please just so very really about into than then
    there here also any some what whats not today now want need like know tell help
    get give ok okay umm hmm how""".split()
)
CONTRACTIONS = {
    "can't": "cannot", "won't": "will not", "n't": " not", "'re": " are",
    "'m": " am", "'ll": " will", "'ve": " have", "'s": "", "'d": " would",
}
_stemmer = PorterStemmer()
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def preprocess(text: str) -> str:
    """Lowercase, expand contractions, tokenize, drop stopwords, stem."""
    text = text.lower().replace("’", "'")
    text = re.sub(r"\bto-do(?=s?\b)|\bto do(?=s?\s+list)", "todo", text)  # "to-do" / "to do list" -> "todo"
    for k, v in CONTRACTIONS.items():
        text = text.replace(k, v)
    all_tokens = _TOKEN_RE.findall(text)
    # If a message is nothing but filler ("how are you"), keep every word rather than matching on nothing.
    tokens = [t for t in all_tokens if t not in STOPWORDS] or all_tokens
    return " ".join(_stemmer.stem(t) for t in tokens)


@dataclass
class Intent:
    name: str
    topic: str
    examples: list[str]
    response: str = ""
    variants: list[str] = field(default_factory=list)  # alternative replies, picked at random
    suggestions: list[str] = field(default_factory=list)
    action: str | None = None  # handled in code (dialogue.py) instead of a canned reply
    label: str | None = None   # short button text used in "did you mean...?"


@dataclass
class Prediction:
    intent: str
    score: float
    ranked: list[tuple[str, float]]  # best score per intent, sorted desc


def load_intents(path: Path = DATA_PATH) -> tuple[dict, list[Intent]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    intents = [Intent(**i) for i in raw["intents"]]
    meta = {k: v for k, v in raw.items() if k != "intents"}
    return meta, intents


class _TfidfBackend:
    name = "tfidf"
    high, low = 0.50, 0.25  # confident / "did you mean" thresholds

    def __init__(self, texts: list[str]):
        self.vec = TfidfVectorizer(preprocessor=preprocess, ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform(texts)

    def scores(self, query: str) -> np.ndarray:
        q = self.vec.transform([query])
        return (self.matrix @ q.T).toarray().ravel()


class _TransformerBackend:
    name = "transformers"
    high, low = 0.60, 0.40

    def __init__(self, texts: list[str], model_name: str):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval()
        self.matrix = self._embed(texts)

    def _embed(self, texts: list[str]) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            enc = self.tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
            out = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            emb = torch.nn.functional.normalize(emb, dim=1)
        return emb.numpy()

    def scores(self, query: str) -> np.ndarray:
        return self.matrix @ self._embed([query])[0]


class IntentEngine:
    def __init__(self, faq_path: Path = DATA_PATH, backend: str | None = None):
        self.meta, self.intents = load_intents(faq_path)
        self.by_name = {i.name: i for i in self.intents}
        self._labels: list[str] = []
        texts: list[str] = []
        for intent in self.intents:
            for ex in intent.examples:
                texts.append(ex)
                self._labels.append(intent.name)
        self._label_arr = np.array(self._labels)

        backend = (backend or os.getenv("CHATBOT_BACKEND", "tfidf")).lower()
        self.backend = self._build_backend(backend, texts)
        log.info("Intent engine ready: backend=%s intents=%d examples=%d",
                 self.backend.name, len(self.intents), len(texts))

    @staticmethod
    def _model_name() -> str:
        return os.getenv("CHATBOT_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    def _build_backend(self, backend: str, texts: list[str]):
        if backend == "transformers":
            try:
                return _TransformerBackend(texts, self._model_name())
            except Exception as exc:  # no network / torch missing / bad model id
                log.warning("Transformer backend unavailable (%s); falling back to tfidf", exc)
        return _TfidfBackend(texts)

    @property
    def high(self) -> float:
        return self.backend.high

    @property
    def low(self) -> float:
        return self.backend.low

    def predict(self, text: str) -> Prediction:
        sims = self.backend.scores(text)
        best: dict[str, float] = {}
        for label, s in zip(self._labels, sims):
            if s > best.get(label, -1.0):
                best[label] = float(s)
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
        top_name, top_score = ranked[0]
        if top_score <= 0:
            top_name = "unknown"
        return Prediction(top_name, max(top_score, 0.0), ranked)
