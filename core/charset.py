"""Standard Korean & ASCII character sets for Phase 2 font generation.

Presets:
  - `ksx2350`: Exact 2,350 standard KS X 1001 Hangul syllables (`가`..`힝`)
  - `full_11317`: All 11,172 modern Hangul syllables (`가`..`힣`) + 51 Hangul compatibility
    Jamo (`ㄱ`..`ㅣ`, e.g. ㅋㅋ/ㅠㅠ) + 94 printable ASCII (`A-Z`, `a-z`, `0-9`, punctuation)
"""

from __future__ import annotations

from functools import lru_cache

KSX1001_HANGUL_COUNT = 2350
ALL_HANGUL_COUNT = 11172
HANGUL_JAMO_COUNT = 51
BASIC_ASCII_COUNT = 94
FULL_KOREAN_CHARSET_COUNT = ALL_HANGUL_COUNT + HANGUL_JAMO_COUNT + BASIC_ASCII_COUNT


@lru_cache(maxsize=1)
def get_ksx1001_hangul() -> list[str]:
    """Return the exact 2,350 standard KS X 1001 Hangul syllables in code order."""
    chars: list[str] = []
    for lead in range(0xB0, 0xC9):
        for trail in range(0xA1, 0xFF):
            try:
                ch = bytes([lead, trail]).decode("euc-kr")
            except UnicodeDecodeError:
                continue
            if len(ch) == 1 and 0xAC00 <= ord(ch) <= 0xD7A3:
                chars.append(ch)
    return chars


@lru_cache(maxsize=1)
def get_all_hangul_syllables() -> list[str]:
    """Return all 11,172 modern Hangul syllables (U+AC00..U+D7A3)."""
    return [chr(cp) for cp in range(0xAC00, 0xD7A4)]


@lru_cache(maxsize=1)
def get_hangul_jamo() -> list[str]:
    """Return 51 Hangul compatibility Jamo (ㄱ..ㅎ, ㅏ..ㅣ: U+3131..U+3163)."""
    return [chr(cp) for cp in range(0x3131, 0x3164)]


@lru_cache(maxsize=1)
def get_basic_ascii() -> list[str]:
    """Return 94 printable ASCII characters (U+0021..U+007E: A-Z, a-z, 0-9, punctuation)."""
    return [chr(cp) for cp in range(0x21, 0x7F)]


@lru_cache(maxsize=1)
def get_full_korean_charset() -> list[str]:
    """Return all 11,317 characters: 11,172 Hangul + 51 Jamo + 94 printable ASCII."""
    return get_all_hangul_syllables() + get_hangul_jamo() + get_basic_ascii()


def get_charset_by_preset(preset: str = "ksx2350") -> list[str]:
    """Resolve a named character set preset."""
    key = (preset or "ksx2350").strip().lower()
    if key in ("full", "full_11317", "all_hangul", "11172"):
        return get_full_korean_charset()
    return get_ksx1001_hangul()
