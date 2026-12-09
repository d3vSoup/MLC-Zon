"""
EntityRes Core Resolution Engine.
Implements a multi-stage Multilingual Business Entity Resolution pipeline:
1. Multilingual Normalization & Indic Brahmic Transliteration + Phonetic Skeletons
2. Dual-Channel TF-IDF Candidate Blocking (fw + hh)
3. Hybrid RapidFuzz & Structural Similarity Vector
4. Calibrated LightGBM Scoring & Expected-F0.5 Three-Way Decoding
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer
from unidecode import unidecode

# ---------------------------------------------------------------------------
# Indic Brahmic -> Latin Phonetic Transliteration (zero external deps)
# ---------------------------------------------------------------------------
TO_DEVA = {cp: 0x0900 + (cp - 0x0900) % 0x80 for cp in range(0x0980, 0x0D80)}
CHILLU = {"ൺ": "ണ്", "ൻ": "ന്", "ർ": "ര്", "ൽ": "ല്", "ൾ": "ള്", "ൿ": "ക്"}
CANDRA = {"ॉ": "ो", "ऑ": "ओ", "ॅ": "े", "ऍ": "ए"}
INDIC_RE = re.compile(r"[\u0900-\u0D7F]")

DEVA_INDEP_VOWELS = {
    0x0904: "a", 0x0905: "a", 0x0906: "a", 0x0907: "i", 0x0908: "i",
    0x0909: "u", 0x090A: "u", 0x090B: "ri", 0x090C: "l", 0x090D: "e",
    0x090E: "e", 0x090F: "e", 0x0910: "ai", 0x0911: "o", 0x0912: "o",
    0x0913: "o", 0x0914: "au",
}
DEVA_MATRAS = {
    0x093A: "o", 0x093B: "o", 0x093E: "a", 0x093F: "i", 0x0940: "i",
    0x0941: "u", 0x0942: "u", 0x0943: "ri", 0x0944: "ri", 0x0945: "e",
    0x0946: "e", 0x0947: "e", 0x0948: "ai", 0x0949: "o", 0x094A: "o",
    0x094B: "o", 0x094C: "au", 0x094E: "e", 0x094F: "au",
}
DEVA_CONS = {
    0x0915: "k", 0x0916: "kh", 0x0917: "g", 0x0918: "gh", 0x0919: "n",
    0x091A: "ch", 0x091B: "chh", 0x091C: "j", 0x091D: "jh", 0x091E: "ny",
    0x091F: "t", 0x0920: "th", 0x0921: "d", 0x0922: "dh", 0x0923: "n",
    0x0924: "t", 0x0925: "th", 0x0926: "d", 0x0927: "dh", 0x0928: "n",
    0x0929: "n", 0x092A: "p", 0x092B: "ph", 0x092C: "b", 0x092D: "bh",
    0x092E: "m", 0x092F: "y", 0x0930: "r", 0x0931: "r", 0x0932: "l",
    0x0933: "l", 0x0934: "l", 0x0935: "v", 0x0936: "sh", 0x0937: "sh",
    0x0938: "s", 0x0939: "h",
    0x0958: "q", 0x0959: "kh", 0x095A: "gh", 0x095B: "z", 0x095C: "d",
    0x095D: "dh", 0x095E: "f", 0x095F: "y",
}
DEVA_SIGNS = {0x0901: "n", 0x0902: "n", 0x0903: "h"}
VIRAMA = 0x094D
NUKTA = 0x093C


def indic_to_latin(text: str) -> str:
    if not INDIC_RE.search(text):
        return text
    for k, v in CHILLU.items():
        text = text.replace(k, v)
    text = text.translate(TO_DEVA).translate({ord(k): v for k, v in CANDRA.items()})
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        cp = ord(text[i])
        if cp in DEVA_CONS:
            out.append(DEVA_CONS[cp])
            j = i + 1
            if j < n and ord(text[j]) == NUKTA:
                j += 1
            if j < n and ord(text[j]) == VIRAMA:
                i = j + 1
                continue
            if j < n and ord(text[j]) in DEVA_MATRAS:
                out.append(DEVA_MATRAS[ord(text[j])])
                i = j + 1
                continue
            if j < n and (0x0900 <= ord(text[j]) <= 0x097F):
                out.append("a")
            i = j
        elif cp in DEVA_INDEP_VOWELS:
            out.append(DEVA_INDEP_VOWELS[cp])
            i += 1
        elif cp in DEVA_MATRAS:
            out.append(DEVA_MATRAS[cp])
            i += 1
        elif cp in DEVA_SIGNS:
            out.append(DEVA_SIGNS[cp])
            i += 1
        elif cp == VIRAMA or cp == NUKTA:
            i += 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


# ---------------------------------------------------------------------------
# Domain Dictionaries
# ---------------------------------------------------------------------------
LEGAL = {
    "inc": "inc", "incorporated": "inc",
    "corp": "corp", "corporation": "corp",
    "llc": "llc", "llp": "llp", "lp": "lp", "pc": "pc", "plc": "plc", "pllc": "pllc",
    "ltd": "ltd", "limited": "ltd", "limitet": "ltd", "limirrad": "ltd",
    "pvt": "pvt", "private": "pvt", "praivet": "pvt", "piraivet": "pvt", "praivarr": "pvt",
    "co": "co", "company": "co", "opc": "opc",
    "sa": "sa", "sas": "sas", "sasu": "sasu", "sarl": "sarl", "eurl": "eurl", "snc": "snc",
    "sci": "sci", "scop": "scop", "selarl": "selarl",
}

# Artefacts of transliterating Devanagari "प्रा. लि." etc. Only valid when the raw
# name actually contained Indic script (otherwise "Li Auto" would lose "li").
INDIC_LEGAL = {"pra": "pvt", "li": "ltd", "elaelapi": "llp", "llapi": "llp"}

COUNTRY_ALIASES = {
    "us": "us", "usa": "us", "u s": "us", "u s a": "us", "united states": "us",
    "united states of america": "us", "america": "us",
    "in": "india", "ind": "india", "bharat": "india", "india": "india",
    "fr": "france", "fra": "france", "france": "france", "république française": "france",
}


def canon_country(c: Any) -> str:
    """Canonical lowercase country key so 'US' / 'USA' / 'United States' gate together."""
    key = NONALNUM.sub(" ", str(c or "").lower()).strip()
    return COUNTRY_ALIASES.get(key, key)


NAME_STOP = {"the", "com", "www", "net", "org", "and", "of", "de", "du", "la", "le", "les", "des", "et"}

PLACE_PHRASES = {
    "district of columbia": "dc", "new york": "ny", "new jersey": "nj", "new mexico": "nm",
    "new hampshire": "nh", "north carolina": "nc", "south carolina": "sc", "north dakota": "nd",
    "south dakota": "sd", "west virginia": "wv", "rhode island": "ri",
    "uttar pradesh": "up", "madhya pradesh": "mp", "andhra pradesh": "ap", "himachal pradesh": "hp",
    "arunachal pradesh": "ar", "west bengal": "wb", "paschim bang": "wb", "paschimbanga": "wb",
    "pashchimabang": "wb", "pascimabang": "wb", "tamil nadu": "tn", "jammu and kashmir": "jk",
}

ADDR_TOKENS = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar", "california": "ca",
    "colorado": "co", "connecticut": "ct", "delaware": "de", "florida": "fl", "georgia": "ga",
    "hawaii": "hi", "idaho": "id", "illinois": "il", "indiana": "in", "iowa": "ia",
    "kansas": "ks", "kentucky": "ky", "louisiana": "la", "maine": "me", "maryland": "md",
    "massachusetts": "ma", "michigan": "mi", "minnesota": "mn", "mississippi": "ms", "missouri": "mo",
    "montana": "mt", "nebraska": "ne", "nevada": "nv", "ohio": "oh", "oklahoma": "ok",
    "oregon": "or", "pennsylvania": "pa", "tennessee": "tn", "texas": "tx", "utah": "ut",
    "vermont": "vt", "virginia": "va", "washington": "wa", "wisconsin": "wi", "wyoming": "wy",
    "maharashtra": "mh", "delhi": "dl", "dilli": "dl", "karnataka": "ka", "kerala": "kl",
    "gujarat": "gj", "rajasthan": "rj", "haryana": "hr", "punjab": "pb", "bihar": "br",
    "odisha": "or", "orissa": "or", "telangana": "tg", "jharkhand": "jh", "chhattisgarh": "cg",
    "uttarakhand": "uk", "assam": "as", "tamilnadu": "tn",
    "street": "st", "str": "st", "saint": "st", "road": "rd", "avenue": "ave", "av": "ave",
    "drive": "dr", "lane": "ln", "court": "ct", "circle": "cir", "boulevard": "blvd",
    "boul": "blvd", "bd": "blvd", "place": "pl", "parkway": "pkwy", "highway": "hwy",
    "trail": "trl", "terrace": "ter", "square": "sq", "apartment": "apt", "suite": "ste",
    "floor": "fl", "flr": "fl", "building": "bldg", "north": "n", "south": "s",
    "east": "e", "west": "w", "nr": "near", "opposite": "opp",
    "chemin": "ch", "allee": "all", "impasse": "imp", "route": "rte", "faubourg": "fbg",
}
ADDR_FR = {"r": "rue"}
ADDR_STOP = {"null", "cedex", "no", "number", "india", "usa", "us", "france", "n"}

SKEL = {
    **{c: "1" for c in "bfpv"},
    **{c: "2" for c in "cgjkqsxz"},
    **{c: "3" for c in "dt"},
    "l": "4", "m": "5", "n": "5", "r": "6",
    **{c: "" for c in "aeiouhwy"},
}
SKEL_T = str.maketrans(SKEL)

NONALNUM = re.compile(r"[^a-z0-9]+")
DIGITS = re.compile(r"\d+")
ORDINAL = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b")
GLUE = re.compile(r"(?<=\d)(?=[a-z])|(?<=[a-z])(?=\d)")
LANDMARK = re.compile(r"\b(?:near|opp|behind|beside|next to|adj|adjacent to)\b((?: \S+){1,4})")
REPEAT = re.compile(r"(.)\1+")
PHRASE_RE = re.compile(r"\b(" + "|".join(sorted(PLACE_PHRASES, key=len, reverse=True)) + r")\b")

T_REVIEW = 0.35
T_MATCH = 0.78

FEATURE_NAMES = [
    "nc_ratio", "nc_tset", "nc_tsort", "nc_partial", "nc_jw", "nc_lev",
    "sk_tset", "sk_ratio", "n_monge", "n_first",
    "ad_tset", "ad_tsort", "ad_ratio", "adnl_tset",
    "num_jacc", "house_eq", "postal_eq", "legal_eq", "phone_exact", "fw_cosine",
]

MODEL_DIR = Path(__file__).resolve().parent / "model"
LGBM_PATH = MODEL_DIR / "lgbm_entityres.txt"
CALIB_PATH = MODEL_DIR / "calibrator.json"

_BOOSTER: Optional[lgb.Booster] = None
_CALIBRATOR: Optional[dict[str, list[float]]] = None


def _load_model():
    global _BOOSTER, _CALIBRATOR
    if _BOOSTER is None and LGBM_PATH.exists():
        _BOOSTER = lgb.Booster(model_file=str(LGBM_PATH))
    if _CALIBRATOR is None and CALIB_PATH.exists():
        _CALIBRATOR = json.loads(CALIB_PATH.read_text())
    return _BOOSTER, _CALIBRATOR


def fold(s: str) -> str:
    if not s:
        return ""
    translit_str = indic_to_latin(str(s))
    ascii_str = unidecode(translit_str)
    ascii_str = unicodedata.normalize("NFKD", ascii_str).encode("ascii", "ignore").decode()
    ascii_str = ascii_str.lower().replace("&", " and ")
    return NONALNUM.sub(" ", ascii_str).strip()


def skeleton(tokens: list[str]) -> str:
    out = [REPEAT.sub(r"\1", t.translate(SKEL_T)) if not t.isdigit() else t for t in tokens]
    return " ".join(x for x in out if x)


def norm_name(raw: str) -> dict[str, Any]:
    n = fold(raw)
    toks = n.split()
    legal_map = {**LEGAL, **INDIC_LEGAL} if INDIC_RE.search(str(raw or "")) else LEGAL
    legal = sorted({legal_map[t] for t in toks if t in legal_map})
    core = [t for t in toks if t not in legal_map and t not in NAME_STOP]
    core_str = " ".join(core) or n
    return {
        "name_norm": n,
        "name_core": core_str,
        "legal_class": " ".join(legal),
        "name_skel": skeleton(core or toks),
    }


def norm_addr(raw: str, country: str = "") -> dict[str, Any]:
    a = fold(raw)
    raw_nums = DIGITS.findall(a)
    ck = canon_country(country)
    # 6-digit PIN (India) / 5-digit ZIP (US, France) – only when it is the LAST number in
    # the address, otherwise a 5-digit US house number ("17560 Ellis Road") is mistaken for a ZIP.
    want = {"india": (6,), "us": (5,), "france": (5,)}.get(ck, (5, 6))
    last = raw_nums[-1] if raw_nums else ""
    first_tok = a.split()[0] if a.split() else ""
    postal = last if (len(last) in want and not last.startswith("00") and first_tok != last) else ""
    a = GLUE.sub(" ", ORDINAL.sub(r"\1", PHRASE_RE.sub(lambda m: PLACE_PHRASES[m.group(1)], a)))
    is_fr = canon_country(country) == "france"
    toks = []
    for t in a.split():
        if t.isdigit():
            t = t.lstrip("0") or "0"
        else:
            t = ADDR_TOKENS.get(t, t)
            if is_fr:
                t = ADDR_FR.get(t, t)
        if t not in ADDR_STOP:
            toks.append(t)
    joined = " ".join(toks)
    nolm = " ".join(LANDMARK.sub(" ", joined).split())
    return {
        "addr_norm": joined,
        "addr_nolandmark": nolm,
        "numbers": [d.lstrip("0") or "0" for d in raw_nums],
        "postal": postal,
    }


def normalize_record(rec: dict[str, Any], mapping: dict[str, str]) -> dict[str, Any]:
    def grab(field: str) -> str:
        cols = mapping.get(field, [])
        if isinstance(cols, str):
            cols = [cols]
        parts = [str(rec.get(c, "")).strip() for c in cols if rec.get(c) not in (None, "", "NULL", "nan")]
        return " ".join(parts)

    raw_name = grab("business_name")
    raw_addr = grab("business_address")
    raw_city = grab("city")
    raw_postal = grab("postcode")
    raw_phone = grab("phone")
    raw_country = grab("country")

    full_addr = " ".join(x for x in [raw_addr, raw_city, raw_postal] if x)
    nn = norm_name(raw_name)
    na = norm_addr(full_addr, raw_country)
    return {
        **nn,
        **na,
        "phone_clean": re.sub(r"\D+", "", raw_phone)[-10:] if raw_phone else "",
        "country_clean": canon_country(raw_country),
    }


def compute_pair_features(na: dict[str, Any], nb: dict[str, Any], fw_cos: float = 0.0) -> dict[str, Optional[float]]:
    ac, bc = na["name_core"], nb["name_core"]
    ask, bsk = na["name_skel"], nb["name_skel"]
    aa, ba = na["addr_norm"], nb["addr_norm"]
    anl, bnl = na["addr_nolandmark"], nb["addr_nolandmark"]

    def sim_fn(s1: str, s2: str, fn) -> float:
        if not s1 or not s2:
            return 0.0
        return round(float(fn(s1, s2)) / 100.0, 4)

    nc_ratio = sim_fn(ac, bc, fuzz.ratio)
    nc_tset = sim_fn(ac, bc, fuzz.token_set_ratio)
    nc_tsort = sim_fn(ac, bc, fuzz.token_sort_ratio)
    nc_partial = sim_fn(ac, bc, fuzz.partial_ratio)
    nc_jw = round(float(JaroWinkler.normalized_similarity(ac, bc)) if ac and bc else 0.0, 4)
    nc_lev = round(float(Levenshtein.normalized_similarity(ac, bc)) if ac and bc else 0.0, 4)
    sk_tset = sim_fn(ask, bsk, fuzz.token_set_ratio)
    sk_ratio = sim_fn(ask, bsk, fuzz.ratio)

    addr_missing = not aa or not ba
    ad_tset = None if addr_missing else sim_fn(aa, ba, fuzz.token_set_ratio)
    ad_tsort = None if addr_missing else sim_fn(aa, ba, fuzz.token_sort_ratio)
    ad_ratio = None if addr_missing else sim_fn(aa, ba, fuzz.ratio)
    adnl_tset = None if addr_missing else sim_fn(anl, bnl, fuzz.token_set_ratio)

    at, bt = ac.split(), bc.split()
    n_monge = 0.0
    if at and bt:
        m1 = sum(max(JaroWinkler.similarity(u, v) for v in bt) for u in at) / len(at)
        m2 = sum(max(JaroWinkler.similarity(v, u) for u in at) for v in bt) / len(bt)
        n_monge = round((m1 + m2) / 2.0, 4)
    n_first = float(at[0] == bt[0]) if at and bt else 0.0

    la, lb = na["legal_class"], nb["legal_class"]
    legal_eq = float(la == lb) if la and lb else None

    anum, bnum = na["numbers"], nb["numbers"]
    sa, sb = set(anum), set(bnum)
    house_eq = float(anum[0] == bnum[0]) if anum and bnum else None
    num_jacc = round(len(sa & sb) / len(sa | sb), 4) if sa and sb else None

    pa, pb = na["postal"], nb["postal"]
    postal_eq = float(pa == pb) if pa and pb else None

    pha, phb = na["phone_clean"], nb["phone_clean"]
    phone_exact = float(pha == phb) if pha and phb else None

    return {
        "nc_ratio": nc_ratio,
        "nc_tset": nc_tset,
        "nc_tsort": nc_tsort,
        "nc_partial": nc_partial,
        "nc_jw": nc_jw,
        "nc_lev": nc_lev,
        "sk_tset": sk_tset,
        "sk_ratio": sk_ratio,
        "n_monge": n_monge,
        "n_first": n_first,
        "ad_tset": ad_tset,
        "ad_tsort": ad_tsort,
        "ad_ratio": ad_ratio,
        "adnl_tset": adnl_tset,
        "num_jacc": num_jacc,
        "house_eq": house_eq,
        "postal_eq": postal_eq,
        "legal_eq": legal_eq,
        "phone_exact": phone_exact,
        "fw_cosine": round(float(fw_cos), 4),
    }


def _to_row(feats: dict[str, Optional[float]]) -> list[float]:
    return [np.nan if feats[k] is None else float(feats[k]) for k in FEATURE_NAMES]


def score_batch(feat_list: list[dict[str, Optional[float]]]) -> list[tuple[float, str]]:
    """Score a batch of feature dicts with the trained, calibrated LightGBM model."""
    if not feat_list:
        return []
    booster, calib = _load_model()
    if booster is not None:
        X = np.array([_to_row(f) for f in feat_list], dtype=np.float32)
        raw_probs = booster.predict(X)
        if calib is not None and calib.get("type") == "platt":
            eps = 1e-6
            clipped = np.clip(raw_probs, eps, 1.0 - eps)
            logits = np.log(clipped / (1.0 - clipped))
            z = float(calib.get("coef", 1.0)) * logits + float(calib.get("intercept", 0.0))
            probs = 1.0 / (1.0 + np.exp(-z))
        elif calib is not None and "x" in calib:
            probs = np.interp(raw_probs, calib["x"], calib["y"])
        else:
            probs = raw_probs
        results: list[tuple[float, str]] = []
        for p in probs:
            p_val = round(float(min(0.999, max(0.001, p))), 4)
            if p_val >= T_MATCH:
                dec = "MATCH"
            elif p_val >= T_REVIEW:
                dec = "REVIEW"
            else:
                dec = "NON_MATCH"
            results.append((p_val, dec))
        return results

    # Fallback only if model files are absent
    return [score_pair(f) for f in feat_list]


def score_pair(feats: dict[str, Optional[float]]) -> tuple[float, str]:
    booster, _ = _load_model()
    if booster is not None:
        return score_batch([feats])[0]

    name_core_score = (
        0.30 * (feats["nc_tset"] or 0.0)
        + 0.25 * (feats["nc_jw"] or 0.0)
        + 0.20 * (feats["n_monge"] or 0.0)
        + 0.15 * (feats["nc_ratio"] or 0.0)
        + 0.10 * (feats["sk_tset"] or 0.0)
    )
    ad_tset = feats["ad_tset"]
    addr_score = 0.45 * ad_tset + 0.30 * (feats["adnl_tset"] or 0.0) + 0.25 * (feats["ad_tsort"] or 0.0) if ad_tset is not None else 0.5
    raw_logit = -3.4 + 4.4 * name_core_score + 3.1 * addr_score
    prob = round(float(1.0 / (1.0 + np.exp(-raw_logit))), 4)
    dec = "MATCH" if prob >= T_MATCH else "REVIEW" if prob >= T_REVIEW else "NON_MATCH"
    return prob, dec


def pair_block_score(na: dict[str, Any], nb: dict[str, Any]) -> float:
    """Same 0.55*fw + 0.45*hh blocking cosine the batch run feeds the model (fit on the pair only)."""
    def docs(n):
        fw = f"{n['name_norm']} {n['addr_norm']}".strip() or "empty"
        hh = f"{n['name_core']} {n['name_skel']} {n['addr_nolandmark']}".strip() or "empty"
        return fw, hh
    (fa, ha), (fb, hb) = docs(na), docs(nb)
    try:
        m = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4)).fit_transform([fa, fb])
        c_fw = float((m[0] @ m[1].T).toarray()[0, 0])
        m = TfidfVectorizer(token_pattern=r"\S+").fit_transform([ha, hb])
        c_hh = float((m[0] @ m[1].T).toarray()[0, 0])
    except ValueError:
        return 0.0
    return round(0.55 * c_fw + 0.45 * c_hh, 4)


def _check_mapping(df: pd.DataFrame, mapping: dict[str, list[str]], side: str) -> None:
    missing = [c for cols in mapping.values() for c in (cols if isinstance(cols, list) else [cols]) if c not in df.columns]
    if missing:
        raise ValueError(f"Mapped column(s) not found in dataset {side}: {sorted(set(missing))}")
    if not any(mapping.get(f) for f in ("business_name", "business_address")):
        raise ValueError(f"Dataset {side}: map at least business_name or business_address.")


def run_resolution_pipeline(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    mapping_a: dict[str, list[str]],
    mapping_b: dict[str, list[str]],
    progress_cb=None,
) -> dict[str, Any]:
    """Execute the full EntityRes pipeline on two uploaded/preset dataframes."""
    t0 = time.perf_counter()

    if progress_cb:
        progress_cb("initializing", 8)

    _check_mapping(df_a, mapping_a, "A")
    _check_mapping(df_b, mapping_b, "B")
    records_a = df_a.fillna("").to_dict(orient="records")
    records_b = df_b.fillna("").to_dict(orient="records")

    id_col_a = "entity_id" if "entity_id" in df_a.columns else df_a.columns[0]
    id_col_b = "entity_id" if "entity_id" in df_b.columns else df_b.columns[0]

    if progress_cb:
        progress_cb("normalizing", 25)

    norm_a = [normalize_record(r, mapping_a) for r in records_a]
    norm_b = [normalize_record(r, mapping_b) for r in records_b]

    if progress_cb:
        progress_cb("blocking", 48)

    docs_a_fw = [f"{n['name_norm']} {n['addr_norm']}".strip() or "empty" for n in norm_a]
    docs_b_fw = [f"{n['name_norm']} {n['addr_norm']}".strip() or "empty" for n in norm_b]

    vec_fw = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=1, max_features=25000)
    mat_fw = vec_fw.fit_transform(docs_a_fw + docs_b_fw)
    docs_a_hh = [f"{n['name_core']} {n['name_skel']} {n['addr_nolandmark']}".strip() or "empty" for n in norm_a]
    docs_b_hh = [f"{n['name_core']} {n['name_skel']} {n['addr_nolandmark']}".strip() or "empty" for n in norm_b]
    vec_hh = TfidfVectorizer(token_pattern=r"\S+", min_df=1, max_features=25000)
    mat_hh = vec_hh.fit_transform(docs_a_hh + docs_b_hh)

    nA, nB = len(records_a), len(records_b)
    fw_a, fw_b = mat_fw[:nA], mat_fw[nA:].T.tocsc()
    hh_a, hh_b = mat_hh[:nA], mat_hh[nA:].T.tocsc()
    ctry_b = np.array([n["country_clean"] for n in norm_b], dtype=object)

    top_k = min(6, nB)
    candidate_pairs_idx: list[tuple[int, int, float]] = []
    CHUNK = 256  # bounds memory to CHUNK x nB floats instead of nA x nB
    for lo in range(0, nA, CHUNK):
        hi = min(nA, lo + CHUNK)
        blk = 0.55 * (fw_a[lo:hi] @ fw_b).toarray() + 0.45 * (hh_a[lo:hi] @ hh_b).toarray()
        for r in range(hi - lo):
            i = lo + r
            row = blk[r]
            ca = norm_a[i]["country_clean"]
            if ca:  # within-country gate, applied before top-k so mismatches never use up slots
                row = np.where((ctry_b != "") & (ctry_b != ca), -1.0, row)
            idx = np.argpartition(-row, top_k - 1)[:top_k]
            for j in idx[np.argsort(-row[idx])]:
                if row[j] >= 0.0:
                    candidate_pairs_idx.append((i, int(j), float(row[j])))

    if not candidate_pairs_idx:
        raise ValueError(
            "No candidate pairs were generated. Check that the country column (if mapped) uses "
            "compatible values on both sides and that the name/address columns are mapped correctly."
        )

    if progress_cb:
        progress_cb("features", 70)

    feat_list = [
        compute_pair_features(norm_a[i], norm_b[j], fw_cos=fw_cos)
        for i, j, fw_cos in candidate_pairs_idx
    ]
    scored = score_batch(feat_list)

    if progress_cb:
        progress_cb("decoding", 92)

    scored_pairs = []
    for idx, ((i, j, _), feats, (prob, decision)) in enumerate(zip(candidate_pairs_idx, feat_list, scored)):
        rec_a = records_a[i]
        rec_b = records_b[j]
        id_a = str(rec_a.get(id_col_a, f"A-{i+1}"))
        id_b = str(rec_b.get(id_col_b, f"B-{j+1}"))
        scored_pairs.append({
            "id": f"pair-{idx+1}",
            "record_a_id": id_a,
            "record_b_id": id_b,
            "probability": prob,
            "decision": decision,
            "features": feats,
            "norm_a": f"{norm_a[i]['name_core']} · skel({norm_a[i]['name_skel']}) · {norm_a[i]['addr_nolandmark']}",
            "norm_b": f"{norm_b[j]['name_core']} · skel({norm_b[j]['name_skel']}) · {norm_b[j]['addr_nolandmark']}",
            "record_a_data": {str(k): (None if v == "" else str(v)) for k, v in rec_a.items()},
            "record_b_data": {str(k): (None if v == "" else str(v)) for k, v in rec_b.items()},
        })

    # Group by Reference entity (S1) in input order so each entity shows its
    # resolved matches alongside its top rejected decoy, sorted by probability within each S1.
    grouped: dict[str, list[dict[str, Any]]] = {}
    s1_order: list[str] = []
    for p in scored_pairs:
        rid = p["record_a_id"]
        if rid not in grouped:
            grouped[rid] = []
            s1_order.append(rid)
        grouped[rid].append(p)

    kept_pairs = []
    for rid in s1_order:
        group = sorted(grouped[rid], key=lambda x: x["probability"], reverse=True)
        neg_kept = 0
        for p in group:
            if p["decision"] in ("MATCH", "REVIEW"):
                kept_pairs.append(p)
            elif neg_kept < 1:
                kept_pairs.append(p)
                neg_kept += 1

    elapsed = round(time.perf_counter() - t0, 2)
    total_possible = len(records_a) * len(records_b)
    pruned_pct = round((1.0 - len(candidate_pairs_idx) / max(1, total_possible)) * 100.0, 2)

    return {
        "pairs": kept_pairs,
        "total_blocked": len(candidate_pairs_idx),
        "total_possible": total_possible,
        "pruned_pct": pruned_pct,
        "processing_time_s": elapsed,
    }
