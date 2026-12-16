"""Local retrieval over the extension cards. No network and no vector service.

Classification passes a label and gets that card. The guide box ranks the
same cards with BM25 over English and Amharic text. The browser copy of this
ranker lives in web/rag.js and uses the same formula.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent / "data" / "manuals.json"


def tokenize(text: str) -> list[str]:
    raw: list[str] = []
    buf: list[str] = []
    for char in text.lower():
        code = ord(char)
        if char.isalnum() or 0x1200 <= code <= 0x137F:
            buf.append(char)
        elif buf:
            raw.append("".join(buf))
            buf = []
    if buf:
        raw.append("".join(buf))
    # Amharic suffixes are extra syllables on the same word (ዝገትን).
    # Keep a copy with the last syllable removed so a query can still match.
    tokens: list[str] = []
    for token in raw:
        tokens.append(token)
        if len(token) >= 4 and all(0x1200 <= ord(char) <= 0x137F for char in token):
            tokens.append(token[:-1])
    return tokens


@lru_cache(maxsize=1)
def load_manuals() -> dict:
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def cards() -> list[dict]:
    return list(load_manuals()["cards"])


def card_for(label: str) -> dict | None:
    for card in cards():
        if card["id"] == label:
            return card
    return None


def chunks() -> list[dict]:
    rows: list[dict] = []
    for card in cards():
        sections = (
            ("signs", "signs_en", "en"),
            ("signs", "signs_am", "am"),
            ("organic", "organic_en", "en"),
            ("organic", "organic_am", "am"),
            ("chemical", "chemical_en", "en"),
            ("chemical", "chemical_am", "am"),
            ("safety", "safety_en", "en"),
            ("safety", "safety_am", "am"),
        )
        for section, key, lang in sections:
            value = card[key]
            lines = value if isinstance(value, list) else [value]
            for line in lines:
                title = card["name_en"] if lang == "en" else card["name_am"]
                rows.append(
                    {
                        "id": card["id"],
                        "section": section,
                        "lang": lang,
                        "text": f"{title}. {line}",
                        "title_en": card["name_en"],
                        "title_am": card["name_am"],
                    }
                )
    return rows


class Retriever:
    def __init__(self, rows: list[dict] | None = None) -> None:
        self.rows = rows if rows is not None else chunks()
        self.docs = [tokenize(row["text"]) for row in self.rows]
        df: dict[str, int] = {}
        for doc in self.docs:
            for token in set(doc):
                df[token] = df.get(token, 0) + 1
        count = max(len(self.docs), 1)
        self.idf = {
            token: math.log(1 + (count - freq + 0.5) / (freq + 0.5)) for token, freq in df.items()
        }
        self.avgdl = sum(len(doc) for doc in self.docs) / count

    def search(self, query: str, limit: int = 5) -> list[dict]:
        query_tokens = tokenize(query)
        ranked: list[tuple[float, int]] = []
        for index, doc in enumerate(self.docs):
            score = _bm25(query_tokens, doc, self.idf, self.avgdl)
            if score > 0:
                ranked.append((score, index))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        hits = []
        for score, index in ranked[:limit]:
            row = dict(self.rows[index])
            row["score"] = round(score, 6)
            hits.append(row)
        return hits

    def advise(self, label: str) -> dict | None:
        return card_for(label)


def _bm25(query: list[str], doc: list[str], idf: dict[str, float], avgdl: float, k1: float = 1.2, b: float = 0.75) -> float:
    if not doc or not query:
        return 0.0
    counts: dict[str, int] = {}
    for token in doc:
        counts[token] = counts.get(token, 0) + 1
    length = len(doc)
    score = 0.0
    for token in query:
        freq = counts.get(token)
        if not freq or token not in idf:
            continue
        denom = freq + k1 * (1 - b + b * length / avgdl)
        score += idf[token] * (freq * (k1 + 1)) / denom
    return score
