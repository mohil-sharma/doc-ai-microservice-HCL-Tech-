import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Literal, Optional

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "here", "hers", "him", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "itself", "just", "may", "me", "might", "more", "most", "my",
    "no", "not", "of", "on", "or", "our", "out", "over", "she", "should", "so",
    "some", "such", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under", "up",
    "us", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "would", "you", "your",
})

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _split_sentences(text: str) -> list[str]:
    """Split text into trimmed, non-empty sentences."""
    normalized = re.sub(r"\s+", " ", text.strip())
    if not normalized:
        return []
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(normalized) if s.strip()]
    return sentences if sentences else [normalized]


def _tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Extract lowercase alphanumeric tokens, optionally filtering stopwords."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not remove_stopwords:
        return tokens
    return [tok for tok in tokens if tok not in _STOPWORDS]


def _trim_to_length(text: str, max_length: int) -> str:
    """Trim text cleanly at a word boundary when exceeding max_length."""
    if len(text) <= max_length:
        return text
    truncated = text[: max(max_length - 3, 1)].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{truncated}..."


@dataclass(frozen=True)
class SummaryResult:
    summary: str
    mode: Literal["openai", "local"]
    latency_ms: float
    compression_ratio: float


@dataclass(frozen=True)
class QAResult:
    answer: str
    confidence: float
    supporting_sentence: Optional[str]
    mode: Literal["openai", "local"]
    latency_ms: float


class LLMService:
    """Service layer supporting OpenAI-compatible LLMs and deterministic local NLP fallback."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        mode: Optional[str] = None,
        client: Optional[AsyncOpenAI] = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "").strip()
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
        self.base_url = base_url if base_url is not None else (os.getenv("OPENAI_BASE_URL", "").strip() or None)

        requested_mode = (mode or os.getenv("LLM_MODE", "")).strip().lower()
        if requested_mode in {"openai", "local"}:
            self.mode: Literal["openai", "local"] = requested_mode  # type: ignore[assignment]
        else:
            self.mode = "openai" if (self.api_key or client is not None) else "local"

        if client is not None:
            self._client: Optional[AsyncOpenAI] = client
        elif self.mode == "openai" and self.api_key:
            self._client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
        else:
            self._client = None
            self.mode = "local"

    @classmethod
    def from_env(cls) -> "LLMService":
        """Create an LLMService instance configured from environment variables."""
        return cls()

    async def summarize_text(
        self,
        text: str,
        max_length: int = 250,
        max_sentences: int = 3,
    ) -> SummaryResult:
        """Summarize input text using OpenAI or local extractive scoring."""
        start = time.perf_counter()
        if self.mode == "openai" and self._client is not None:
            summary = await self._summarize_with_openai(text, max_length)
        else:
            summary = self._summarize_locally(text, max_length=max_length, max_sentences=max_sentences)

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        compression_ratio = round(len(summary) / max(len(text), 1), 3)
        return SummaryResult(
            summary=summary,
            mode=self.mode,
            latency_ms=latency_ms,
            compression_ratio=compression_ratio,
        )

    async def answer_question(self, context: str, question: str) -> QAResult:
        """Answer a question grounded in context using OpenAI or local lexical matching."""
        start = time.perf_counter()
        if self.mode == "openai" and self._client is not None:
            answer, confidence, supporting = await self._answer_with_openai(context, question)
        else:
            answer, confidence, supporting = self._answer_locally(context, question)

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return QAResult(
            answer=answer,
            confidence=confidence,
            supporting_sentence=supporting,
            mode=self.mode,
            latency_ms=latency_ms,
        )

    async def _summarize_with_openai(self, text: str, max_length: int) -> str:
        assert self._client is not None
        response = await self._client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a concise technical summarizer. Return only factual key points "
                        f"present in the source text within {max_length} characters."
                    ),
                },
                {"role": "user", "content": text},
            ],
        )
        content = (response.choices[0].message.content or "").strip()
        return _trim_to_length(content, max_length) if content else self._summarize_locally(text, max_length)

    async def _answer_with_openai(
        self, context: str, question: str
    ) -> tuple[str, float, Optional[str]]:
        assert self._client is not None
        response = await self._client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer the question strictly using the provided context. "
                        "If the context does not contain the answer, reply with: "
                        "'Insufficient information in the provided context to answer this question.'"
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion:\n{question}",
                },
            ],
        )
        answer = (response.choices[0].message.content or "").strip()
        insufficient = "insufficient information" in answer.lower()
        confidence = 0.15 if insufficient else 0.92
        _, _, best_supporting = self._answer_locally(context, question)
        return answer, confidence, (None if insufficient else best_supporting)

    @staticmethod
    def _summarize_locally(text: str, max_length: int = 250, max_sentences: int = 3) -> str:
        sentences = _split_sentences(text)
        if not sentences:
            return ""
        if len(sentences) == 1:
            return _trim_to_length(sentences[0], max_length)

        doc_tokens = _tokenize(text, remove_stopwords=True)
        if not doc_tokens:
            return _trim_to_length(" ".join(sentences[:max_sentences]), max_length)

        freq = Counter(doc_tokens)
        max_freq = max(freq.values())
        weights = {word: count / max_freq for word, count in freq.items()}

        scored: list[tuple[int, float, str]] = []
        total_sentences = len(sentences)
        for idx, sentence in enumerate(sentences):
            tokens = _tokenize(sentence, remove_stopwords=True)
            if not tokens:
                continue
            tf_score = sum(weights[tok] for tok in tokens) / (len(tokens) ** 0.6)
            position_boost = 1.15 if idx == 0 else (1.05 if idx < total_sentences * 0.3 else 1.0)
            scored.append((idx, tf_score * position_boost, sentence))

        if not scored:
            return _trim_to_length(" ".join(sentences[:max_sentences]), max_length)

        top_sentences = sorted(scored, key=lambda item: item[1], reverse=True)[:max_sentences]
        ordered_sentences = [item[2] for item in sorted(top_sentences, key=lambda item: item[0])]

        selected: list[str] = []
        for sentence in ordered_sentences:
            candidate = " ".join(selected + [sentence])
            if len(candidate) <= max_length or not selected:
                selected.append(sentence)

        return _trim_to_length(" ".join(selected), max_length)

    @staticmethod
    def _answer_locally(context: str, question: str) -> tuple[str, float, Optional[str]]:
        sentences = _split_sentences(context)
        q_tokens = _tokenize(question, remove_stopwords=True)
        if not sentences or not q_tokens:
            return "Insufficient information in the provided context to answer this question.", 0.0, None

        q_set = set(q_tokens)
        q_bigrams = set(zip(q_tokens, q_tokens[1:]))
        asks_quantity_or_time = any(
            cue in question.lower() for cue in ("when", "how many", "how much", "percentage", "year", "date", "port")
        )

        best_score = 0.0
        best_sentence: Optional[str] = None

        for sentence in sentences:
            s_tokens = _tokenize(sentence, remove_stopwords=True)
            if not s_tokens:
                continue
            s_set = set(s_tokens)
            unigram_recall = len(q_set & s_set) / len(q_set)

            s_bigrams = set(zip(s_tokens, s_tokens[1:]))
            bigram_bonus = (len(q_bigrams & s_bigrams) / len(q_bigrams)) * 0.25 if q_bigrams else 0.0
            numeric_bonus = 0.1 if (asks_quantity_or_time and re.search(r"\d", sentence)) else 0.0

            score = unigram_recall + bigram_bonus + numeric_bonus
            if score > best_score:
                best_score = score
                best_sentence = sentence

        if best_sentence is None or best_score < 0.2:
            return (
                "Insufficient information in the provided context to answer this question.",
                round(min(best_score, 0.19), 2),
                None,
            )

        confidence = round(min(best_score, 0.98), 2)
        return best_sentence, confidence, best_sentence
