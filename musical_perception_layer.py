# -*- coding: utf-8 -*-
from __future__ import annotations
import numpy as np
import pandas as pd

def _clip01(x):
    try:
        return float(np.clip(x, 0, 1))
    except Exception:
        return 0.5

def _gaussian(x, target, sigma):
    try:
        x = float(x)
        if not np.isfinite(x):
            return 0.5
        return float(np.exp(-0.5 * ((x-target)/sigma)**2))
    except Exception:
        return 0.5

def musical_perception(row: dict) -> dict:
    """
    Traduz métricas físicas em percepção provável do músico.
    Escalas 0-100.
    """
    iqb = float(row.get("iqb_score", 50))
    blc = float(row.get("blc_score", 50))
    ps = float(row.get("printability_score", 50))
    sc45 = float(row.get("spectral_centroid_45_normalized", 9.5))
    flow = float(row.get("mean_flow_l_s", 1.15))
    re = float(row.get("mean_reynolds", 75000))
    helm = float(row.get("helmholtz_frequency_hz", 350))
    dead = float(row.get("dead_zone_mean", 0.4))
    bl_loss = float(row.get("boundary_layer_loss_mean", 0.25))
    throat_transition = float(row.get("throat_transition_mean", 0.1))
    rail_asym = float(row.get("rail_asymmetry_mean", 0.2))
    mean_v = float(row.get("mean_velocity_m_s", 80))
    max_v = float(row.get("max_velocity_m_s", 120))

    brightness = 100 * _clip01((sc45 - 6.5) / 7.0)
    darkness = 100 - brightness
    free_blowing = 100 * _clip01(0.55*_gaussian(flow, 1.25, 0.65) + 0.25*_clip01(float(row.get("printability_throat_component", 0.5))) + 0.20*(blc/100))
    resistance = 100 - free_blowing
    attack_response = 100 * _clip01(0.45*(blc/100) + 0.25*_gaussian(re, 80000, 60000) + 0.20*_gaussian(sc45, 10.5, 2.2) + 0.10*(1 - throat_transition))
    pp_control = 100 * _clip01(0.40*(blc/100) + 0.25*(1-rail_asym) + 0.20*(1-bl_loss) + 0.15*_gaussian(flow, 1.0, 0.5))
    projection = 100 * _clip01(0.35*_gaussian(re, 95000, 70000) + 0.30*_gaussian(sc45, 11.0, 2.8) + 0.20*_gaussian(mean_v, 85, 45) + 0.15*(iqb/100))
    stability = 100 * _clip01(0.35*(blc/100) + 0.25*_clip01(mean_v / max(max_v, 1e-9)) + 0.20*(1-throat_transition) + 0.20*(1-rail_asym))
    altissimo = 100 * _clip01(0.30*_gaussian(sc45, 11.5, 2.5) + 0.25*_gaussian(helm, 430, 180) + 0.25*(blc/100) + 0.20*_gaussian(re, 90000, 70000))
    warmth = 100 * _clip01(0.45*_gaussian(sc45, 8.0, 2.0) + 0.25*_gaussian(helm, 280, 180) + 0.20*_clip01(dead) + 0.10*(1 - brightness/100))

    mps = 0.20*attack_response + 0.18*stability + 0.15*projection + 0.15*pp_control + 0.12*altissimo + 0.10*free_blowing + 0.10*(iqb)
    ams = 0.55*mps + 0.25*float(row.get("nmi_score", 50)) + 0.20*ps

    if brightness >= 70:
        tone_label = "brilhante/projetado"
    elif brightness <= 35:
        tone_label = "escuro/encorpado"
    else:
        tone_label = "equilibrado com brilho moderado"

    if resistance >= 65:
        resistance_label = "resistente"
    elif resistance <= 35:
        resistance_label = "livre"
    else:
        resistance_label = "média"

    if projection >= 75:
        use_case = "big band, solo, música amplificada"
    elif warmth >= 70:
        use_case = "jazz tradicional, câmara, som cheio"
    else:
        use_case = "uso versátil/estudo/protótipo equilibrado"

    return {
        "tone_brightness_score": brightness,
        "tone_darkness_score": darkness,
        "free_blowing_score": free_blowing,
        "resistance_score": resistance,
        "attack_response_score": attack_response,
        "pp_control_score": pp_control,
        "projection_score": projection,
        "stability_score": stability,
        "altissimo_score": altissimo,
        "warmth_score": warmth,
        "musician_perception_score": mps,
        "acoustic_musical_score": ams,
        "tone_label": tone_label,
        "resistance_label": resistance_label,
        "recommended_use_case": use_case,
        "musician_summary": (
            f"Tendência: {tone_label}; resistência {resistance_label}; "
            f"projeção {projection:.1f}/100; ataque {attack_response:.1f}/100; "
            f"controle em pianíssimo {pp_control:.1f}/100."
        ),
    }

def apply_musical_perception(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        rows.append(musical_perception(row.to_dict()))
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
