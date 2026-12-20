"""Small, dependency-free text features shared by the cache and router.

The cache embedding and the baseline router use signed feature hashing. This is
a lexical embedding: it is free, deterministic and fast, but it is not a neural
sentence embedding. The trade-off is documented in the README.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")
_WORD_RE = re.compile(r"[A-Za-z0-9+#_'-]+(?:\.[A-Za-z0-9+#_'-]+)*|[.!?]")
_APOSTROPHE = "\u2019"
_MAX_HASH_CHARS = 8000
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "his", "how", "i", "if", "in", "into", "is", "it", "its", "me",
    "my", "of", "on", "or", "our", "she", "should", "so", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "to", "was",
    "we", "were", "what", "when", "where", "which", "who", "why", "will",
    "with", "would", "you", "your",
}
_NEGATIONS = {
    "not", "no", "never", "without", "except", "cannot", "can't", "don't",
    "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't", "won't",
    "wouldn't", "shouldn't", "couldn't", "nor", "neither",
}

ROUTER_HASH_DIM = 2048
LENGTH_FEATURES = 6


_IS_CONTRACTIONS = re.compile(r"\b(what|who|where|when|why|how|that|it|he|she|there|here)'s\b")
_CONTRACTIONS = (
    (re.compile(r"\blet's\b"), "let us"),
    (re.compile(r"\bcan't\b"), "cannot"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\b(\w+)n't\b"), r"\1 not"),
    (re.compile(r"\b(\w+)'re\b"), r"\1 are"),
    (re.compile(r"\b(\w+)'ve\b"), r"\1 have"),
    (re.compile(r"\b(\w+)'ll\b"), r"\1 will"),
    (re.compile(r"\b(\w+)'d\b"), r"\1 would"),
    (re.compile(r"\b(\w+)'m\b"), r"\1 am"),
    (re.compile(r"\b(\w+)'s\b"), r"\1"),
)


def normalise_for_tokens(text: str) -> str:
    """Expand common contractions and drop possessives before tokenizing."""
    lowered = text.lower().replace(_APOSTROPHE, "'")
    lowered = _IS_CONTRACTIONS.sub(r"\1 is", lowered)
    for pattern, replacement in _CONTRACTIONS:
        lowered = pattern.sub(replacement, lowered)
    return lowered


def _light_stem(token: str) -> str:
    """Very small plural normaliser; it never touches stop words or negations."""
    if token in _STOP_WORDS or token in _NEGATIONS or len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [_light_stem(token) for token in TOKEN_RE.findall(normalise_for_tokens(text))]


def content_tokens(text: str) -> list[str]:
    """Tokens with common question/function words removed (for overlap checks)."""
    return [token for token in tokenize(text) if token not in _STOP_WORDS and len(token) > 1]


def estimate_tokens(text: str) -> int:
    """Cheap token estimate: about four characters per token, never zero."""
    return max(1, (len(text) + 3) // 4)


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    index = value % dim
    sign = 1.0 if (value >> 63) == 0 else -1.0
    return index, sign


def hash_embed(
    text: str,
    dim: int = 512,
    char_weight: float = 0.35,
    bigram_weight: float = 0.75,
) -> list[float]:
    """Signed feature hashing over word unigrams, word bigrams and char 4-grams."""
    if dim < 8:
        raise ValueError("embedding dimension must be at least 8")
    tokens = tokenize(text[:_MAX_HASH_CHARS])
    vector = [0.0] * dim
    if not tokens:
        return vector

    unigrams = Counter(tokens)
    for token, count in unigrams.items():
        index, sign = _hash_feature("w:" + token, dim)
        vector[index] += sign * (1.0 + math.log(count))
        padded = f"^{token}$"
        if len(padded) >= 5:
            for start in range(len(padded) - 3):
                gram = padded[start : start + 4]
                index, sign = _hash_feature("c:" + gram, dim)
                vector[index] += sign * char_weight
    for left, right in zip(tokens, tokens[1:]):
        index, sign = _hash_feature("b:" + left + " " + right, dim)
        vector[index] += sign * bigram_weight

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


def cosine_similarity(left: list[float] | tuple[float, ...], right: list[float] | tuple[float, ...]) -> float:
    if len(left) != len(right):
        raise ValueError("embedding dimensions differ")
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    if norm_left == 0.0 or norm_right == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_left * norm_right)))


CacheGuard = tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]

# Request words and light fillers that commonly differ between paraphrases.
# They are ignored only by the guard's content-token check; content nouns such as
# "string", "list", "france" and "germany" are never ignored.
_GUARD_GENERIC = {
    "please", "kindly", "tell", "explain", "describe", "give", "show", "know",
    "briefly", "quickly", "simple", "simply", "just", "really", "actually",
    "maybe", "want", "need", "like", "let", "help", "question", "answer",
    "write", "create", "draft", "solve", "calculate", "compare", "summarize",
    "define", "city",
}
_PROPER_IGNORE = _STOP_WORDS | _NEGATIONS | _GUARD_GENERIC | {
    "list", "name", "suppose", "imagine", "consider", "discuss", "analyze",
    "analyse", "evaluate", "find", "build", "make", "implement", "generate",
}


def cache_guard(text: str) -> CacheGuard:
    """Extract anchors that a safe cache hit must preserve.

    Returns sorted (proper_nouns, numbers, negations, content_tokens). Two
    prompts may share a cached answer only when all four sets match exactly.
    Proper nouns are detected at every position, so sentence-initial names are
    not skipped. Lowercase prompts are protected by the content-token set: a
    swap such as "capital of france" vs "capital of germany", or "reverse a
    string" vs "reverse a list", changes the set and blocks the hit.
    """
    raw_tokens = _WORD_RE.findall(text)
    proper: set[str] = set()
    negation: set[str] = set()
    for token in raw_tokens:
        if token in ".!?":
            continue
        lower = token.lower().replace(_APOSTROPHE, "'")
        if lower in _NEGATIONS:
            negation.add(lower)
        base = lower[:-2] if lower.endswith("'s") else lower.rstrip("'")
        if (
            token[0].isupper()
            and base != "i"
            and base not in _PROPER_IGNORE
            and base not in _NEGATIONS
        ):
            proper.add(base)
    numbers = tuple(sorted(re.findall(r"\b\d+(?:[.,]\d+)*\b", text)))
    content = tuple(sorted({token for token in content_tokens(text) if token not in _GUARD_GENERIC}))
    return (tuple(sorted(proper)), numbers, tuple(sorted(negation)), content)


def cache_guard_messages(messages: list[dict]) -> CacheGuard:
    """Build one guard from every message, including system and earlier turns.

    A system-prompt change or an earlier-turn subject change must not reuse a
    cached answer, so all message contents contribute anchors.
    """
    parts: list[str] = []
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, dict):
                    text = part.get("text") or part.get("content")
                    if isinstance(text, str):
                        parts.append(text)
    return cache_guard("\n".join(parts))


def difficulty_features(text: str, dim: int = ROUTER_HASH_DIM) -> list[float]:
    """Embedding followed by six length and format features for the baseline."""
    tokens = tokenize(text)
    vector = hash_embed(text, dim=dim)
    count = len(tokens)
    digits = sum(character.isdigit() for character in text)
    length_features = [
        math.log1p(count) / 5.0,
        min(count, 200) / 200.0,
        min(text.count("?"), 3) / 3.0,
        1.0 if "```" in text else 0.0,
        (digits / max(1, len(text))) * 10.0,
        min(text.count("\n"), 10) / 10.0,
    ]
    return vector + length_features
