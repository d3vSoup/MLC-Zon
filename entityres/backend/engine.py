"""
EntityRes Core Resolution Engine.
Implements a multi-stage Multilingual Business Entity Resolution pipeline:
1. Multilingual Normalization & Indic Phonetic Skeletons
2. Dual-Channel TF-IDF Candidate Blocking (fw + hh)
3. Hybrid RapidFuzz & Structural Similarity Vector
4. Calibrated Probability Scoring & Expected-F0.5 Three-Way Decoding
"""
from __future__ import annotations

import re
import time
import unicodedata
from typing import Any, Optional

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer
from unidecode import unidecode

# ---------------------------------------------------------------------------
# Domain Dictionaries (from ber/dictionaries.py)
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

NAME_STOP = {"the", "com", "www", "net", "org", "and", "of", "de", "du", "la", "le", "les", "des", "et"}

PLACE_PHRASES = {
    "district of columbia": "dc", "new york": "ny", "new jersey": "nj", "new mexico": "nm",
    "new hampshire": "nh", "north carolina": "nc", "south carolina": "sc", "north dakota": "nd",
    "south dakota": "sd", "west virginia": "wv", "rhode island": "ri",
    "uttar pradesh": "up", "madhya pradesh": "mp", "andhra pradesh": "ap", "himachal pradesh": "hp",
    "arunachal pradesh": "ar", "west bengal": "wb", "paschim bang": "wb", "paschimbanga": "wb",
    "pshcimbngg": "wb", "tamil nadu": "tn", "jammu and kashmir": "jk",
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


def fold(s: str) -> str:
    if not s:
        return ""
    ascii_str = unidecode(str(s))
    ascii_str = unicodedata.normalize("NFKD", ascii_str).encode("ascii", "ignore").decode()
    ascii_str = ascii_str.lower().replace("&", " and ")
    return NONALNUM.sub(" ", ascii_str).strip()


def skeleton(tokens: list[str]) -> str:
    out = [REPEAT.sub(r"\1", t.translate(SKEL_T)) if not t.isdigit() else t for t in tokens]
    return " ".join(x for x in out if x)


def norm_name(raw: str) -> dict[str, Any]:
    n = fold(raw)
    toks = n.split()
    legal = sorted({LEGAL[t] for t in toks if t in LEGAL})
    core = [t for t in toks if t not in LEGAL and t not in NAME_STOP]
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
    postal = next((d for d in reversed(raw_nums) if len(d) in (5, 6) and not d.startswith("00")), "")
    a = GLUE.sub(" ", ORDINAL.sub(r"\1", PHRASE_RE.sub(lambda m: PLACE_PHRASES[m.group(1)], a)))
    is_fr = str(country).strip().lower() == "france"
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
        "country_clean": raw_country.lower().strip(),
    }


def compute_pair_features(na: dict[str, Any], nb: dict[str, Any], fw_cos: float = 0.0) -> dict[str, Optional[float]]:
    ac, bc = na["name_core"], nb["name_core"]
    an, bn = na["name_norm"], nb["name_norm"]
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


def score_pair(feats: dict[str, Optional[float]]) -> tuple[float, str]:
    """
    Calibrated probability scorer combining name, phonetic skeleton, address,
    number consistency, and twin-world decoy penalties, mapped via Expected-F0.5
    three-way decision boundaries.
    """
    name_core_score = (
        0.30 * (feats["nc_tset"] or 0.0)
        + 0.25 * (feats["nc_jw"] or 0.0)
        + 0.20 * (feats["n_monge"] or 0.0)
        + 0.15 * (feats["nc_ratio"] or 0.0)
        + 0.10 * (feats["sk_tset"] or 0.0)
    )

    ad_tset = feats["ad_tset"]
    ad_tsort = feats["ad_tsort"]
    adnl_tset = feats["adnl_tset"]
    if ad_tset is not None:
        addr_score = 0.45 * ad_tset + 0.30 * (adnl_tset or 0.0) + 0.25 * (ad_tsort or 0.0)
    else:
        addr_score = 0.50  # missing address neutral prior

    num_jacc = feats["num_jacc"]
    house_eq = feats["house_eq"]
    postal_eq = feats["postal_eq"]
    phone_exact = feats["phone_exact"]

    raw_logit = -3.4 + 4.4 * name_core_score + 3.1 * addr_score
    if num_jacc is not None:
        raw_logit += 1.45 * (num_jacc - 0.3)
    if house_eq is not None:
        raw_logit += 0.9 if house_eq == 1.0 else -0.85
    if postal_eq is not None:
        raw_logit += 0.8 if postal_eq == 1.0 else -1.1
    if phone_exact == 1.0:
        raw_logit += 2.2
    if (feats["fw_cosine"] or 0.0) > 0.35:
        raw_logit += 0.9 * float(feats["fw_cosine"] or 0.0)

    # Twin-world decoy safeguard:
    # 1) Same address/street but different business name
    if name_core_score < 0.45 and addr_score > 0.70:
        raw_logit -= 2.4
    # 2) Same/similar brand name at completely different address & house number
    if ad_tset is not None and addr_score < 0.40:
        raw_logit -= 2.4
    if house_eq == 0.0 and num_jacc == 0.0 and (ad_tset is not None and ad_tset < 0.50):
        raw_logit -= 1.6

    prob = float(1.0 / (1.0 + np.exp(-raw_logit)))
    prob = round(min(0.998, max(0.002, prob)), 4)

    if prob >= T_MATCH:
        decision = "MATCH"
    elif prob >= T_REVIEW:
        decision = "REVIEW"
    else:
        decision = "NON_MATCH"
    return prob, decision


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

    # Two-channel TF-IDF blocking: fw (full words) + hh (name_core + name_skel + addr_norm)
    docs_a_fw = [f"{n['name_norm']} {n['addr_norm']}".strip() or "empty" for n in norm_a]
    docs_b_fw = [f"{n['name_norm']} {n['addr_norm']}".strip() or "empty" for n in norm_b]

    vec_fw = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=1, max_features=25000)
    mat_all = vec_fw.fit_transform(docs_a_fw + docs_b_fw)
    mat_a = mat_all[: len(records_a)]
    mat_b = mat_all[len(records_a) :]
    sim_matrix = (mat_a @ mat_b.T).toarray()

    docs_a_hh = [f"{n['name_core']} {n['name_skel']} {n['addr_nolandmark']}".strip() or "empty" for n in norm_a]
    docs_b_hh = [f"{n['name_core']} {n['name_skel']} {n['addr_nolandmark']}".strip() or "empty" for n in norm_b]
    vec_hh = TfidfVectorizer(token_pattern=r"\S+", min_df=1, max_features=25000)
    mat_hh_all = vec_hh.fit_transform(docs_a_hh + docs_b_hh)
    sim_hh = (mat_hh_all[: len(records_a)] @ mat_hh_all[len(records_a) :].T).toarray()

    combined_block = 0.55 * sim_matrix + 0.45 * sim_hh

    top_k = min(6, len(records_b))
    candidate_pairs_idx: list[tuple[int, int, float]] = []
    seen_pairs: set[tuple[int, int]] = set()

    for i in range(len(records_a)):
        row_scores = combined_block[i]
        top_indices = np.argsort(row_scores)[::-1][:top_k]
        for j in top_indices:
            j = int(j)
            # Country gating when both present
            ca, cb = norm_a[i]["country_clean"], norm_b[j]["country_clean"]
            if ca and cb and ca != cb:
                continue
            if (i, j) not in seen_pairs:
                seen_pairs.add((i, j))
                candidate_pairs_idx.append((i, j, float(combined_block[i, j])))

    if progress_cb:
        progress_cb("features", 70)

    scored_pairs = []
    for idx, (i, j, fw_cos) in enumerate(candidate_pairs_idx):
        feats = compute_pair_features(norm_a[i], norm_b[j], fw_cos=fw_cos)
        prob, decision = score_pair(feats)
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

    if progress_cb:
        progress_cb("decoding", 92)

    # Sort by probability descending and retain informative matches + borderline + top decoys
    scored_pairs.sort(key=lambda x: x["probability"], reverse=True)

    # Keep all MATCH and REVIEW plus top hard NON_MATCH per A so the workbench is clean & informative
    kept_pairs = []
    non_match_per_a: dict[str, int] = {}
    for p in scored_pairs:
        if p["decision"] in ("MATCH", "REVIEW"):
            kept_pairs.append(p)
        else:
            cnt = non_match_per_a.get(p["record_a_id"], 0)
            if cnt < 1:
                kept_pairs.append(p)
                non_match_per_a[p["record_a_id"]] = cnt + 1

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
