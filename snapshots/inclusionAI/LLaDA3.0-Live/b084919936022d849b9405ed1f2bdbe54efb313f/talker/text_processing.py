# coding=utf-8
"""Self-contained ZH/EN text chunking, language resolution, and optional streaming TN for LLaDA-Live Talker."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import List, Optional, Tuple


CODEC_LANGUAGE_ID_MAP = {
    "chinese": 2055,
    "english": 2050,
}

LANGUAGE_ALIASES = {
    "zh": "chinese",
    "zh-cn": "chinese",
    "zh_cn": "chinese",
    "chinese": "chinese",
    "2055": "chinese",
    2055: "chinese",
    "en": "english",
    "en-us": "english",
    "en_us": "english",
    "english": "english",
    "2050": "english",
    2050: "english",
    "auto": "auto",
}


@dataclass(frozen=True)
class LanguageProfile:
    canonical_lang: str
    runtime_lang_arg: str
    codec_language_id: int
    target_chars: int
    max_chars: int
    max_weighted_units: int
    max_frames: int
    chunk_max_frames_min: int
    chunk_max_frames_mult: float


LANG_PROFILES = {
    "chinese": LanguageProfile(
        canonical_lang="chinese",
        runtime_lang_arg="Chinese",
        codec_language_id=2055,
        target_chars=100,
        max_chars=148,
        max_weighted_units=140,
        max_frames=18000,
        chunk_max_frames_min=200,
        chunk_max_frames_mult=6.5,
    ),
    "english": LanguageProfile(
        canonical_lang="english",
        runtime_lang_arg="English",
        codec_language_id=2050,
        target_chars=320,
        max_chars=480,
        max_weighted_units=75,
        max_frames=22000,
        chunk_max_frames_min=250,
        chunk_max_frames_mult=14.0,
    ),
}


def resolve_language(language: Optional[str | int], text: str = "") -> LanguageProfile:
    if language is not None:
        key = language if isinstance(language, int) else str(language).strip().lower()
        canonical = LANGUAGE_ALIASES.get(key)
        if canonical in LANG_PROFILES:
            return LANG_PROFILES[canonical]
        if canonical != "auto":
            raise ValueError(
                f"Unsupported language={language!r}. Expected zh/Chinese/2055, en/English/2050, or auto."
            )
    zh_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    en_letters = sum(1 for ch in text if ("a" <= ch.lower() <= "z"))
    if zh_chars == 0 and en_letters > 0:
        return LANG_PROFILES["english"]
    if en_letters > zh_chars * 3 and zh_chars < 6:
        return LANG_PROFILES["english"]
    return LANG_PROFILES["chinese"]


_ZH_STRONG_BREAKS = "。！？!?\n；;"
_ZH_WEAK_BREAKS = "，,、：:"


def split_zh_chunks(text: str, target_chars: int = 100) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= target_chars + 48:
        return [text]

    chunks: List[str] = []
    n = len(text)
    pos = 0
    while pos < n:
        rem = n - pos
        if rem <= target_chars + 48:
            part = text[pos:].strip()
            if part:
                chunks.append(part)
            break
        hi = min(n, pos + target_chars + 40)
        lo = min(hi, pos + max(24, target_chars // 2))
        cut = -1
        for i in range(min(n, pos + target_chars + 24) - 1, lo - 1, -1):
            if text[i] in _ZH_STRONG_BREAKS:
                cut = i + 1
                break
        if cut < 0:
            for i in range(hi - 1, lo - 1, -1):
                if text[i] in _ZH_STRONG_BREAKS:
                    cut = i + 1
                    break
        if cut < 0:
            for i in range(min(n, pos + target_chars + 24) - 1, lo - 1, -1):
                if text[i] in _ZH_WEAK_BREAKS:
                    cut = i + 1
                    break
        if cut < 0:
            cut = min(n, pos + target_chars)
        part = text[pos:cut].strip()
        if part:
            chunks.append(part)
        pos = cut
    return chunks or [text]


_EN_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\(\[])")
_EN_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:])\s+")
_EN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*")


def estimate_en_weighted_words(text: str) -> int:
    total = 0
    for tok in re.findall(r"\S+", text):
        if any(c.isdigit() for c in tok):
            total += max(3, len(re.findall(r"\d+", tok)) * 2 + 1)
        elif tok.isupper() and len(re.sub(r"[^A-Z]", "", tok)) >= 2:
            total += max(2, len(re.sub(r"[^A-Z]", "", tok)))
        else:
            total += 1
    return total


def split_en_chunks(
    text: str,
    target_chars: int = 320,
    max_chars: int = 480,
    max_weighted_words: int = 75,
) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if len(text) <= target_chars + 60 and estimate_en_weighted_words(text) <= max_weighted_words:
        return [text]

    sents = [s.strip() for s in _EN_SENT_SPLIT_RE.split(text) if s.strip()]
    units: List[str] = []
    for sent in sents:
        if len(sent) <= max_chars and estimate_en_weighted_words(sent) <= max_weighted_words:
            units.append(sent)
            continue
        clauses = [c.strip() for c in _EN_CLAUSE_SPLIT_RE.split(sent) if c.strip()]
        buf = ""
        for cl in clauses:
            cand = f"{buf} {cl}".strip() if buf else cl
            if not buf or (len(cand) <= target_chars and estimate_en_weighted_words(cand) <= max_weighted_words):
                buf = cand
            else:
                units.append(buf)
                buf = cl
        if buf:
            units.append(buf)

    final_units: List[str] = []
    for u in units:
        if len(u) <= max_chars and estimate_en_weighted_words(u) <= max_weighted_words:
            final_units.append(u)
            continue
        words = u.split()
        buf = ""
        for w in words:
            cand = f"{buf} {w}".strip() if buf else w
            if not buf or (len(cand) <= target_chars and estimate_en_weighted_words(cand) <= max_weighted_words):
                buf = cand
            else:
                final_units.append(buf)
                buf = w
        if buf:
            final_units.append(buf)

    chunks: List[str] = []
    cur = ""
    for u in final_units:
        cand = f"{cur} {u}".strip() if cur else u
        if not cur or (len(cand) <= target_chars and estimate_en_weighted_words(cand) <= max_weighted_words):
            cur = cand
        else:
            chunks.append(cur)
            cur = u
    if cur:
        chunks.append(cur)
    return chunks or [text]


def count_spoken_units(text: str, canonical_lang: str) -> int:
    if canonical_lang == "english":
        return max(1, len(_EN_WORD_RE.findall(text)))
    return max(1, len(re.sub(r"\s+", "", text)))


def normalize_text_optional_zh(text: str, enabled: bool = False) -> Tuple[str, bool]:
    """Optional Chinese text normalization via wetext if installed; gracefully no-ops otherwise."""
    if not enabled or not re.search(r"\d", text):
        return text, False
    try:
        import wetext
        norm = wetext.Normalizer(lang="zh", operator="tn")
        out = norm.normalize(text)
        return out, (out != text)
    except Exception:
        try:
            from tn.chinese.normalizer import Normalizer
            norm = Normalizer(full_to_half=False, overwrite_cache=False)
            out = norm.normalize(text)
            return out, (out != text)
        except Exception:
            return text, False
