# -*- coding: utf-8 -*-
from __future__ import annotations
import numpy as np
import pandas as pd

def fdm_penalties(row):
    throat_component = float(row.get("printability_throat_component", 0.5))
    throat_area = float(row.get("throat_area_mm2_p05", np.nan))
    throat_area_score = 0.5 if not np.isfinite(throat_area) else float(np.clip((throat_area - 2.0) / 10.0, 0, 1))
    wall_proxy = np.clip(0.65 * throat_component + 0.35 * throat_area_score, 0, 1)
    penalty_thin = 10.0 * (1.0 - wall_proxy)

    rail_p95 = float(np.clip(row.get("rail_asymmetry_p95", 0.5), 0, 1))
    bl_p95 = float(np.clip(row.get("boundary_layer_loss_p95", 0.5), 0, 1))
    corner_risk = np.clip(0.55 * rail_p95 + 0.45 * bl_p95, 0, 1)
    penalty_corners = 7.0 * corner_risk

    transition_p95 = float(np.clip(row.get("throat_transition_p95", 0.5), 0, 1))
    support_risk = np.clip(0.50 * transition_p95 + 0.30 * rail_p95 + 0.20 * bl_p95, 0, 1)
    penalty_support = 8.0 * support_risk

    return {
        "fdm_penalty_thin_walls": penalty_thin,
        "fdm_penalty_impossible_corners": penalty_corners,
        "fdm_penalty_excessive_support": penalty_support,
        "fdm_total_penalty": penalty_thin + penalty_corners + penalty_support,
    }

def make_print_profile(row):
    throat = float(row.get("throat_area_mm2_p05", np.nan))
    printability = float(row.get("printability_score", 70))
    op1 = str(row.get("operation_1", ""))
    op2 = str(row.get("operation_2", ""))
    profile = {
        "instrument": row.get("instrument", "unknown"),
        "stl_name": row.get("stl_name"),
        "candidate_score": row.get("acoustic_musical_score", row.get("nmi_score")),
        "material": "PLA+ para teste; PETG-CF ou Nylon-CF para protótipo funcional",
        "nozzle_mm": 0.40,
        "layer_height_mm": 0.10,
        "line_width_mm": 0.42,
        "wall_loops": 8,
        "top_bottom_layers": 10,
        "infill_percent": 100,
        "infill_pattern": "gyroid ou rectilinear",
        "print_speed_mm_s": 25,
        "outer_wall_speed_mm_s": 15,
        "nozzle_temp_c": "205-215 PLA+ / 235-250 PETG-CF",
        "bed_temp_c": "55-60 PLA+ / 75-85 PETG-CF",
        "cooling_percent": 70,
        "brim_mm": 8,
        "support": "tree_support_buildplate_only",
        "support_angle_deg": 50,
        "orientation": "vertical_tip_up_table_accessible",
        "postprocess_table": "lapear mesa em vidro com lixa 400/600/1200; conferir com luz rasante",
        "sealing_strategy": "cianoacrilato fino ou resina UV fina; curar 24h; relapear mesa",
        "quality_control": "teste de bolhas em água; teste de sucção com palheta; inspeção de trilhos",
    }
    if printability < 70:
        profile.update({"layer_height_mm": 0.08, "wall_loops": 10, "top_bottom_layers": 12, "print_speed_mm_s": 20, "outer_wall_speed_mm_s": 12, "brim_mm": 10})
    if np.isfinite(throat) and throat < 5:
        profile.update({"layer_height_mm": 0.08, "wall_loops": max(profile["wall_loops"], 10), "sealing_strategy": "resina UV fina na garganta e câmara; evitar excesso para não fechar throat"})
    if "tip_opening" in op1 or "tip_opening" in op2 or "facing" in op1 or "facing" in op2:
        profile.update({"orientation": "mesa_para_cima_ou_45graus_para_reduzir_degraus_na_face", "postprocess_table": "lapear mesa obrigatoriamente; conferir facing e abertura; evitar arredondar trilhos"})
    if "chamber" in op1 or "chamber" in op2:
        profile.update({"support": "tree_support_buildplate_only; evitar suporte dentro da câmara", "sealing_strategy": "selante muito fino na câmara; manter microtextura funcional"})
    return profile

def generate_print_profiles(df):
    return pd.DataFrame([make_print_profile(r) for _, r in df.iterrows()])
