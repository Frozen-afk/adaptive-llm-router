"""Rule-based domain tags. LMSYS Arena has no domain labels, so these are rules."""

from __future__ import annotations

import re

DOMAINS = ("coding", "math", "writing", "reasoning", "factual")
GENERAL = "general"

_KEYWORDS: dict[str, dict[str, int]] = {
    "coding": {
        "python": 3, "javascript": 3, "typescript": 3, "java": 3, "c++": 3,
        "code": 3, "coding": 3, "function": 2, "bug": 2, "debug": 2,
        "algorithm": 3, "sql": 3, "regex": 3, "api": 2, "implement": 2,
        "program": 2, "compile": 2, "array": 2, "react": 2, "docker": 2,
        "kubernetes": 2, "database": 2, "git": 2, "recursion": 2,
        "recursive": 2, "data structure": 3, "complexity": 2, "class": 1,
        "endpoint": 2, "server": 1, "hash map": 2, "linked list": 2,
    },
    "math": {
        "solve": 2, "calculate": 3, "equation": 3, "probability": 3,
        "integral": 3, "integrate": 2, "derivative": 3, "differentiate": 2,
        "theorem": 3, "prime": 2, "fraction": 3, "algebra": 3, "geometry": 3,
        "matrix": 2, "percentage": 2, "statistics": 2, "compute": 2,
        "proof": 2, "prove": 2, "polynomial": 3, "combinatorics": 3,
        "variance": 2, "sum of": 2, "product of": 2, "modulo": 2,
    },
    "writing": {
        "write": 2, "essay": 3, "poem": 3, "story": 3, "email": 3,
        "summarize": 3, "summary": 2, "rewrite": 3, "draft": 2, "letter": 2,
        "blog": 3, "caption": 2, "translate": 3, "paraphrase": 3,
        "outline": 2, "headline": 2, "tone": 2, "paragraph": 2, "haiku": 3,
    },
    "reasoning": {
        "why": 2, "compare": 2, "trade-off": 3, "tradeoff": 3, "tradeoffs": 3,
        "design": 3, "architecture": 3, "strategy": 3, "rate limiter": 3, "rate limiting": 3,
        "analyze": 2,
        "analyse": 2, "evaluate": 2, "logic": 3, "argument": 2,
        "optimize": 2, "decision": 2, "reason": 2, "scenario": 2,
        "approach": 1, "system design": 3, "pros and cons": 3, "should": 1,
    },
    "factual": {
        "what": 1, "who": 2, "when": 2, "where": 2, "capital": 3,
        "define": 3, "definition": 2, "meaning": 2, "history": 2,
        "how many": 2, "which": 1, "born": 2, "located": 2, "population": 2,
        "largest": 2, "tallest": 2, "longest": 2, "speed of": 2,
    },
}

_PATTERNS = {
    domain: [(phrase, weight, re.compile(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])")) for phrase, weight in words.items()]
    for domain, words in _KEYWORDS.items()
}


def classify_domain(text: str) -> tuple[str, float, dict[str, float]]:
    """Return (domain, confidence, scores). Unknown text is tagged "general"."""
    lowered = text.lower()
    scores = {domain: 0.0 for domain in DOMAINS}
    for domain in DOMAINS:
        for _phrase, weight, pattern in _PATTERNS[domain]:
            hits = len(pattern.findall(lowered))
            if hits:
                scores[domain] += weight + 0.5 * min(hits - 1, 3)
    top_score = max(scores.values())
    if top_score <= 0:
        return GENERAL, 0.0, scores
    top_domain = max(DOMAINS, key=lambda domain: (scores[domain], -DOMAINS.index(domain)))
    total = sum(scores.values())
    return top_domain, round(scores[top_domain] / total, 4), scores
