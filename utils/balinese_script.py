"""Balinese script metadata, Unicode mapping, and syllabic transliteration assembler."""

AKSARA_INFO = {
    "Ba": {"unicode": "ᬩ", "latin": "ba", "base": "b", "category": "Wianjana"},
    "Ca": {"unicode": "ᬘ", "latin": "ca", "base": "c", "category": "Wianjana"},
    "Da": {"unicode": "ᬤ", "latin": "da", "base": "d", "category": "Wianjana"},
    "Ga": {"unicode": "ᬕ", "latin": "ga", "base": "g", "category": "Wianjana"},
    "Ha": {"unicode": "ᬳ", "latin": "ha", "base": "h", "category": "Wianjana"},
    "Ja": {"unicode": "ᬚ", "latin": "ja", "base": "j", "category": "Wianjana"},
    "Ka": {"unicode": "ᬓ", "latin": "ka", "base": "k", "category": "Wianjana"},
    "La": {"unicode": "ᬮ", "latin": "la", "base": "l", "category": "Wianjana"},
    "Ma": {"unicode": "ᬫ", "latin": "ma", "base": "m", "category": "Wianjana"},
    "Na": {"unicode": "ᬦ", "latin": "na", "base": "n", "category": "Wianjana"},
    "Nga": {"unicode": "ᬗ", "latin": "nga", "base": "ng", "category": "Wianjana"},
    "Nya": {"unicode": "ᬜ", "latin": "nya", "base": "ny", "category": "Wianjana"},
    "Pa": {"unicode": "ᬧ", "latin": "pa", "base": "p", "category": "Wianjana"},
    "Ra": {"unicode": "ᬭ", "latin": "ra", "base": "r", "category": "Wianjana"},
    "Sa": {"unicode": "ᬲ", "latin": "sa", "base": "s", "category": "Wianjana"},
    "Ta": {"unicode": "ᬢ", "latin": "ta", "base": "t", "category": "Wianjana"},
    "Wa": {"unicode": "ᬯ", "latin": "wa", "base": "w", "category": "Wianjana"},
    "Ya": {"unicode": "ᬬ", "latin": "ya", "base": "y", "category": "Wianjana"},
    "Pengangge suara - Pepet": {
        "unicode": "ᭂ",
        "latin": "e",
        "short": "Pepet (ê)",
        "category": "Pengangge Suara",
        "role": "ABOVE",
    },
    "Pengangge suara - Suku": {
        "unicode": "ᬸ",
        "latin": "u",
        "short": "Suku (u)",
        "category": "Pengangge Suara",
        "role": "BELOW",
    },
    "Pengangge suara - Taleng": {
        "unicode": "ᬾ",
        "latin": "e",
        "short": "Taleng (é)",
        "category": "Pengangge Suara",
        "role": "LEFT",
    },
    "Pengangge suara - Taleng Tedong": {
        "unicode": "ᭀ",
        "latin": "o",
        "short": "Taleng Tedong (o)",
        "category": "Pengangge Suara",
        "role": "AROUND",
    },
    "Pengangge suara - Tedong": {
        "unicode": "ᬵ",
        "latin": "a",
        "short": "Tedong (ā)",
        "category": "Pengangge Suara",
        "role": "RIGHT",
    },
    "Pengangge suara - Ulu": {
        "unicode": "ᬶ",
        "latin": "i",
        "short": "Ulu (i)",
        "category": "Pengangge Suara",
        "role": "ABOVE",
    },
    "Pengangge tengenan - Adeg Adeg": {
        "unicode": "᭄",
        "latin": "",
        "short": "Adeg-adeg (mati)",
        "category": "Pengangge Tengenan",
        "role": "RIGHT",
    },
    "Pengangge tengenan - Bisah (h)": {
        "unicode": "ᬄ",
        "latin": "h",
        "short": "Bisah (-h)",
        "category": "Pengangge Tengenan",
        "role": "RIGHT",
    },
    "Pengangge tengenan - Cecek (ng)": {
        "unicode": "ᬂ",
        "latin": "ng",
        "short": "Cecek (-ng)",
        "category": "Pengangge Tengenan",
        "role": "ABOVE",
    },
    "Pengangge tengenan - Surang (r)": {
        "unicode": "ᬃ",
        "latin": "r",
        "short": "Surang (-r)",
        "category": "Pengangge Tengenan",
        "role": "ABOVE",
    },
}

WIANJANA_LABELS = {k for k, v in AKSARA_INFO.items() if v["category"] == "Wianjana"}
ABOVE_LABELS = {
    "Pengangge suara - Ulu",
    "Pengangge suara - Pepet",
    "Pengangge tengenan - Cecek (ng)",
    "Pengangge tengenan - Surang (r)",
}
BELOW_LABELS = {"Pengangge suara - Suku"}
LEFT_LABELS = {"Pengangge suara - Taleng"}
RIGHT_LABELS = {
    "Pengangge suara - Tedong",
    "Pengangge tengenan - Bisah (h)",
    "Pengangge tengenan - Adeg Adeg",
}


def get_short_label(label: str) -> str:
    info = AKSARA_INFO.get(label)
    if not info:
        return label
    return info.get("short", label)


def get_unicode(label: str) -> str:
    info = AKSARA_INFO.get(label)
    return info["unicode"] if info else ""


def get_category(label: str) -> str:
    info = AKSARA_INFO.get(label)
    return info["category"] if info else "Lainnya"


def assemble_transliteration(tokens):
    """Assemble ordered token dicts into Balinese Unicode and Latin text.

    Each token dict should contain:
        - label: predicted class name
        - role: spatial role ('MAIN', 'ABOVE', 'BELOW', 'LEFT', 'RIGHT')
        - space_before: bool (True if a word gap precedes this token)
        - newline_before: bool (True if a new line precedes this token)
    """
    if not tokens:
        return {"latin": "", "unicode": "", "syllables": []}

    syllables = []
    # Group tokens into syllabic units.
    # A syllable typically consists of optional LEFT ('Taleng'), one MAIN Wianjana,
    # optional ABOVE/BELOW/RIGHT modifiers.
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        space_before = bool(tok.get("space_before", False))
        newline_before = bool(tok.get("newline_before", False))
        lbl = tok["label"]

        # Handle leading Taleng followed by a Wianjana
        if lbl == "Pengangge suara - Taleng" and i + 1 < n and tokens[i + 1]["label"] in WIANJANA_LABELS:
            base_tok = tokens[i + 1]
            mods = [tok]
            j = i + 2
            while j < n and tokens[j]["label"] not in WIANJANA_LABELS and not tokens[j].get("space_before") and not tokens[j].get("newline_before"):
                # Stop if next token is Taleng (starts next syllable)
                if tokens[j]["label"] == "Pengangge suara - Taleng":
                    break
                mods.append(tokens[j])
                j += 1
            syl = _build_syllable(base_tok, mods, space_before, newline_before)
            syllables.append(syl)
            i = j
            continue

        if lbl in WIANJANA_LABELS:
            mods = []
            j = i + 1
            while j < n and tokens[j]["label"] not in WIANJANA_LABELS and not tokens[j].get("space_before") and not tokens[j].get("newline_before"):
                if tokens[j]["label"] == "Pengangge suara - Taleng":
                    break
                mods.append(tokens[j])
                j += 1
            syl = _build_syllable(tok, mods, space_before, newline_before)
            syllables.append(syl)
            i = j
            continue

        # Standalone pengangge (e.g., single-symbol upload)
        info = AKSARA_INFO.get(lbl, {})
        syllables.append({
            "latin": info.get("latin", lbl.lower()),
            "unicode": info.get("unicode", ""),
            "labels": [lbl],
            "space_before": space_before,
            "newline_before": newline_before,
        })
        i += 1

    latin_parts = []
    unicode_parts = []
    for idx, syl in enumerate(syllables):
        if idx > 0:
            if syl["newline_before"]:
                latin_parts.append("\n")
                unicode_parts.append("\n")
            elif syl["space_before"]:
                latin_parts.append(" ")
                unicode_parts.append(" ")
        latin_parts.append(syl["latin"])
        unicode_parts.append(syl["unicode"])

    return {
        "latin": "".join(latin_parts).strip(),
        "unicode": "".join(unicode_parts).strip(),
        "syllables": syllables,
    }


def _build_syllable(base_tok, mod_tokens, space_before, newline_before):
    base_lbl = base_tok["label"]
    base_info = AKSARA_INFO[base_lbl]
    consonant = base_info["base"]
    vowel = "a"
    coda = ""
    unicode_str = base_info["unicode"]

    mod_labels = [m["label"] for m in mod_tokens]
    has_taleng = "Pengangge suara - Taleng" in mod_labels
    has_tedong = "Pengangge suara - Tedong" in mod_labels

    if has_taleng and has_tedong:
        vowel = "o"
        unicode_str += AKSARA_INFO["Pengangge suara - Taleng Tedong"]["unicode"]
    elif "Pengangge suara - Taleng Tedong" in mod_labels:
        vowel = "o"
        unicode_str += AKSARA_INFO["Pengangge suara - Taleng Tedong"]["unicode"]
    elif has_taleng:
        vowel = "e"
        unicode_str += AKSARA_INFO["Pengangge suara - Taleng"]["unicode"]
    elif "Pengangge suara - Ulu" in mod_labels:
        vowel = "i"
        unicode_str += AKSARA_INFO["Pengangge suara - Ulu"]["unicode"]
    elif "Pengangge suara - Suku" in mod_labels:
        vowel = "u"
        unicode_str += AKSARA_INFO["Pengangge suara - Suku"]["unicode"]
    elif "Pengangge suara - Pepet" in mod_labels:
        vowel = "e"
        unicode_str += AKSARA_INFO["Pengangge suara - Pepet"]["unicode"]
    elif has_tedong:
        vowel = "a"
        unicode_str += AKSARA_INFO["Pengangge suara - Tedong"]["unicode"]

    if "Pengangge tengenan - Adeg Adeg" in mod_labels:
        vowel = ""
        unicode_str += AKSARA_INFO["Pengangge tengenan - Adeg Adeg"]["unicode"]

    if "Pengangge tengenan - Surang (r)" in mod_labels:
        coda += "r"
        unicode_str += AKSARA_INFO["Pengangge tengenan - Surang (r)"]["unicode"]
    if "Pengangge tengenan - Cecek (ng)" in mod_labels:
        coda += "ng"
        unicode_str += AKSARA_INFO["Pengangge tengenan - Cecek (ng)"]["unicode"]
    if "Pengangge tengenan - Bisah (h)" in mod_labels:
        coda += "h"
        unicode_str += AKSARA_INFO["Pengangge tengenan - Bisah (h)"]["unicode"]

    return {
        "latin": f"{consonant}{vowel}{coda}",
        "unicode": unicode_str,
        "labels": [base_lbl] + mod_labels,
        "space_before": space_before,
        "newline_before": newline_before,
    }
