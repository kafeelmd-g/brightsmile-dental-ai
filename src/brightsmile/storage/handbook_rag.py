"""Pure-stdlib hybrid BM25 + TF-IDF cosine RAG service over synthetic handbook chapters."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from pydantic import BaseModel

from brightsmile.models.clinic import HandbookSearchResult

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_HEADING_RE = re.compile(r"^#\s+(HB-SEC-\d{2})\s*:\s*(.+)$", re.MULTILINE)
_CODE_RE = re.compile(r"\b(?:hb-sec-\d{2}|bs-\d{3})\b")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "with",
    }
)


class HandbookDocument(BaseModel):
    """Single synthetic dental clinical handbook chapter loaded from disk."""

    section_id: str
    title: str
    content: str
    path: str


class HandbookRAGService:
    """Deterministic hybrid BM25 + TF-IDF cosine retriever over data/handbook/HB-SEC-*.md."""

    def __init__(self, handbook_dir: Path | str) -> None:
        self.handbook_dir = Path(handbook_dir)
        self._documents: list[HandbookDocument] = []
        self._by_id: dict[str, HandbookDocument] = {}
        self._doc_tokens: list[list[str]] = []
        self._doc_tf: list[Counter[str]] = []
        self._idf: dict[str, float] = {}
        self._tfidf_vectors: list[dict[str, float]] = []
        self._avgdl: float = 0.0
        self._load_and_index()

    def _load_and_index(self) -> None:
        if not self.handbook_dir.exists():
            return
        files = sorted(self.handbook_dir.glob("HB-SEC-*.md"))
        for file_path in files:
            content = file_path.read_text(encoding="utf-8")
            match = _HEADING_RE.search(content)
            if match:
                section_id = match.group(1).strip()
                title = match.group(2).strip()
            else:
                section_id = file_path.stem
                title = file_path.stem
            doc = HandbookDocument(
                section_id=section_id,
                title=title,
                content=content,
                path=str(file_path),
            )
            self._documents.append(doc)
            self._by_id[section_id] = doc
            tokens = self._tokenize(f"{section_id} {title} {content}")
            self._doc_tokens.append(tokens)
            self._doc_tf.append(Counter(tokens))

        num_docs = len(self._documents)
        if num_docs == 0:
            return

        self._avgdl = sum(len(toks) for toks in self._doc_tokens) / num_docs
        df: Counter[str] = Counter()
        for tf_counter in self._doc_tf:
            for term in tf_counter:
                df[term] += 1

        for term, freq in df.items():
            self._idf[term] = math.log((num_docs - freq + 0.5) / (freq + 0.5) + 1.0)

        for tf_counter in self._doc_tf:
            vec: dict[str, float] = {}
            norm_sq = 0.0
            for term, count in tf_counter.items():
                weight = (1.0 + math.log(count)) * self._idf.get(term, 0.0)
                vec[term] = weight
                norm_sq += weight * weight
            norm = math.sqrt(norm_sq) or 1.0
            self._tfidf_vectors.append({k: v / norm for k, v in vec.items()})

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        raw = _TOKEN_RE.findall(text.lower())
        tokens: list[str] = []
        for tok in raw:
            if tok in _STOPWORDS:
                continue
            tokens.append(tok)
            if "-" in tok and not _CODE_RE.fullmatch(tok):
                for part in tok.split("-"):
                    if part and part not in _STOPWORDS:
                        tokens.append(part)
        return tokens

    def list_toc(self) -> list[dict[str, str]]:
        """Return ordered table of contents for all loaded handbook sections."""
        return [
            {"section_id": doc.section_id, "title": doc.title}
            for doc in self._documents
        ]

    def valid_section_ids(self) -> set[str]:
        """Return set of all valid loaded HB-SEC-xx section identifiers."""
        return set(self._by_id.keys())

    def get_section(self, section_id: str) -> HandbookDocument | None:
        """Fetch a full handbook chapter by its section ID."""
        return self._by_id.get(section_id)

    def search(self, query: str, top_k: int = 4) -> list[HandbookSearchResult]:
        """Search handbook chapters using hybrid BM25 + TF-IDF cosine + exact code boost."""
        query_tokens = self._tokenize(query)
        if not query_tokens or not self._documents:
            return []

        query_codes = set(_CODE_RE.findall(query.lower()))
        query_tf = Counter(query_tokens)

        # Build L2-normalized query TF-IDF vector
        q_vec: dict[str, float] = {}
        q_norm_sq = 0.0
        for term, count in query_tf.items():
            idf = self._idf.get(term, 0.0)
            if idf > 0.0:
                weight = (1.0 + math.log(count)) * idf
                q_vec[term] = weight
                q_norm_sq += weight * weight
        q_norm = math.sqrt(q_norm_sq) or 1.0
        q_vec = {k: v / q_norm for k, v in q_vec.items()}

        # Compute raw BM25 scores across all docs
        k1 = 1.5
        b = 0.75
        bm25_scores: list[float] = []
        for idx, tf_counter in enumerate(self._doc_tf):
            dl = len(self._doc_tokens[idx]) or 1
            score = 0.0
            for term in query_tokens:
                freq = tf_counter.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + k1 * (1.0 - b + b * (dl / (self._avgdl or 1.0)))
                score += idf * (freq * (k1 + 1.0)) / denom
            bm25_scores.append(score)

        max_bm25 = max(bm25_scores) if bm25_scores else 0.0
        scored: list[tuple[float, HandbookDocument]] = []
        for idx, doc in enumerate(self._documents):
            norm_bm25 = (bm25_scores[idx] / max_bm25) if max_bm25 > 0.0 else 0.0
            d_vec = self._tfidf_vectors[idx]
            cosine = sum(q_w * d_vec.get(term, 0.0) for term, q_w in q_vec.items())
            code_boost = 0.0
            if query_codes:
                doc_lower = f"{doc.section_id} {doc.content}".lower()
                if any(code in doc_lower for code in query_codes):
                    code_boost = 0.35
            combined = 0.55 * norm_bm25 + 0.45 * cosine + code_boost
            if combined > 0.0:
                scored.append((round(min(1.0, combined), 4), doc))

        scored.sort(key=lambda item: (-item[0], item[1].section_id))
        results: list[HandbookSearchResult] = []
        for score, doc in scored[: max(1, top_k)]:
            excerpt = self._extract_excerpt(doc.content, set(query_tokens))
            results.append(
                HandbookSearchResult(
                    section_id=doc.section_id,
                    title=doc.title,
                    excerpt=excerpt,
                    score=score,
                )
            )
        return results

    def _extract_excerpt(self, content: str, query_terms: set[str], max_len: int = 320) -> str:
        paragraphs = [
            p.strip()
            for p in content.split("\n\n")
            if p.strip() and not p.strip().startswith("# ") and not p.strip().startswith("> ")
        ]
        if not paragraphs:
            return content[:max_len].strip()
        best_para = max(
            paragraphs,
            key=lambda para: len(set(self._tokenize(para)) & query_terms),
        )
        cleaned = " ".join(best_para.split())
        if len(cleaned) <= max_len:
            return cleaned
        return cleaned[: max_len - 3].rstrip() + "..."
