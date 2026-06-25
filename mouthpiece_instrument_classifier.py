# -*- coding: utf-8 -*-
from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple
import numpy as np

INSTRUMENT_LABELS = [
    "soprano_sax", "alto_sax", "tenor_sax", "baritone_sax",
    "clarinet", "bass_clarinet", "contrabass_clarinet", "unknown"
]

def infer_instrument_from_name(name: str) -> Tuple[str, float, str]:
    s = Path(str(name)).stem.lower()
    rules = [
        ("contrabass_clarinet", 0.96, ["contra_baixo", "contrabaixo", "contrabass", "contra-alto", "contra_alto"]),
        ("bass_clarinet", 0.94, ["clarone", "bass_clarinet", "clarinete_baixo", "baixo_clarinet", "baixo"]),
        ("baritone_sax", 0.94, ["baritone", "baritono", "barítono", "bari_sax", "bari"]),
        ("tenor_sax", 0.92, ["tenor", "sax_tenor", "tsax"]),
        ("alto_sax", 0.92, ["alto", "sax_alto", "asax"]),
        ("soprano_sax", 0.92, ["soprano", "sax_soprano", "ssax"]),
        ("clarinet", 0.88, ["clarinet", "clarinete", "bb_clarinet", "sib_clarinet"]),
    ]
    for label, conf, terms in rules:
        if any(t in s for t in terms):
            return label, conf, f"nome contém {label}"
    return "unknown", 0.0, "nome sem pista confiável"

def _score_range(x: float, lo: float, hi: float, margin: float) -> float:
    if not np.isfinite(x):
        return 0.0
    if lo <= x <= hi:
        return 1.0
    if x < lo:
        return float(np.exp(-0.5 * ((lo - x) / max(margin, 1e-9)) ** 2))
    return float(np.exp(-0.5 * ((x - hi) / max(margin, 1e-9)) ** 2))

def classify_by_geometry(metrics: Dict[str, float]) -> Tuple[str, float, Dict[str, float]]:
    length = float(metrics.get("length_mm", np.nan))
    mid_dim = float(metrics.get("bbox_mid_dim_mm", np.nan))
    throat = float(metrics.get("throat_area_mm2_p05", np.nan))
    chamber = float(metrics.get("chamber_area_mm2_p95", np.nan))
    volume = float(metrics.get("cavity_volume_est_mm3", np.nan))
    wh = float(metrics.get("width_height_ratio", np.nan))

    profiles = {
        "soprano_sax": {"length": (60, 88, 15), "mid_dim": (12, 24, 8), "throat": (1.2, 12, 8), "chamber": (80, 330, 160), "volume": (3000, 16000, 9000)},
        "alto_sax": {"length": (72, 98, 15), "mid_dim": (16, 30, 8), "throat": (1.5, 18, 10), "chamber": (120, 460, 180), "volume": (6000, 24000, 10000)},
        "tenor_sax": {"length": (88, 122, 18), "mid_dim": (20, 38, 10), "throat": (2.0, 28, 14), "chamber": (180, 650, 220), "volume": (10000, 36000, 14000)},
        "baritone_sax": {"length": (105, 155, 25), "mid_dim": (26, 52, 14), "throat": (4.0, 45, 20), "chamber": (300, 1050, 320), "volume": (20000, 70000, 25000)},
        "clarinet": {"length": (50, 80, 15), "mid_dim": (10, 22, 7), "throat": (0.8, 9, 7), "chamber": (40, 260, 120), "volume": (2000, 12000, 7000)},
        "bass_clarinet": {"length": (75, 115, 20), "mid_dim": (16, 34, 10), "throat": (1.5, 20, 12), "chamber": (120, 520, 200), "volume": (7000, 30000, 13000)},
        "contrabass_clarinet": {"length": (115, 190, 35), "mid_dim": (28, 65, 18), "throat": (5, 60, 25), "chamber": (350, 1500, 450), "volume": (25000, 100000, 35000)},
    }
    weights = {"length": 0.30, "mid_dim": 0.18, "throat": 0.18, "chamber": 0.14, "volume": 0.14, "wh": 0.06}
    scores = {}
    for label, p in profiles.items():
        s = 0.0
        s += weights["length"] * _score_range(length, *p["length"])
        s += weights["mid_dim"] * _score_range(mid_dim, *p["mid_dim"])
        s += weights["throat"] * _score_range(throat, *p["throat"])
        s += weights["chamber"] * _score_range(chamber, *p["chamber"])
        s += weights["volume"] * _score_range(volume, *p["volume"])
        if np.isfinite(wh):
            s += weights["wh"] * (_score_range(wh, 0.75, 2.60, 0.7) if "sax" in label else _score_range(wh, 0.55, 1.80, 0.6))
        else:
            s += weights["wh"] * 0.5
        scores[label] = float(np.clip(s, 0.0, 1.0))

    best = max(scores, key=scores.get)
    sorted_scores = sorted(scores.values(), reverse=True)
    margin = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else sorted_scores[0]
    confidence = float(np.clip(0.70 * scores[best] + 0.30 * min(1.0, margin / 0.25), 0.0, 1.0))
    if confidence < 0.35:
        return "unknown", confidence, scores
    return best, confidence, scores

def classify_instrument(stl_name: str, metrics: Dict[str, float], force_instrument: str | None = None) -> Dict[str, object]:
    if force_instrument and force_instrument != "auto":
        return {
            "instrument": force_instrument,
            "instrument_confidence": 1.0,
            "instrument_method": "forced",
            "instrument_name_guess": force_instrument,
            "instrument_geometry_guess": force_instrument,
        }
    name_label, name_conf, name_reason = infer_instrument_from_name(stl_name)
    geom_label, geom_conf, geom_scores = classify_by_geometry(metrics)
    if name_label != "unknown" and name_conf >= 0.85:
        if geom_label == "unknown" or geom_conf < 0.45 or geom_label == name_label:
            final, conf, method = name_label, max(name_conf, geom_conf), f"name_priority: {name_reason}"
        else:
            final, conf, method = name_label, max(0.55, 0.70 * name_conf + 0.30 * geom_conf - 0.20), f"name_geometry_conflict: name={name_label}, geometry={geom_label}"
    else:
        final, conf, method = geom_label, geom_conf, "geometry"
    out = {
        "instrument": final,
        "instrument_confidence": float(conf),
        "instrument_method": method,
        "instrument_name_guess": name_label,
        "instrument_geometry_guess": geom_label,
    }
    for k, v in geom_scores.items():
        out[f"instrument_score_{k}"] = float(v)
    return out

def infer_reed_width_mm(instrument: str, default: float = 14.0) -> float:
    return {
        "soprano_sax": 10.0, "alto_sax": 13.0, "tenor_sax": 14.0, "baritone_sax": 17.0,
        "clarinet": 11.5, "bass_clarinet": 14.0, "contrabass_clarinet": 20.0,
    }.get(str(instrument), default)

def default_fundamental_hz(instrument: str, default: float = 220.0) -> float:
    return {
        "soprano_sax": 392.0, "alto_sax": 261.63, "tenor_sax": 220.0, "baritone_sax": 110.0,
        "clarinet": 220.0, "bass_clarinet": 110.0, "contrabass_clarinet": 55.0,
    }.get(str(instrument), default)
