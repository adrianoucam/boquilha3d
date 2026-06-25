# -*- coding: utf-8 -*-
"""
evaluate_mouthpiece_designspace_batch_v2.py

Avalia automaticamente várias boquilhas originais e todas as variações STL geradas pelo
generate_mouthpiece_designspace_variants_v2.py.

O programa:
1. Lê a pasta com:
   - original/
   - variants/
   - manifest_variants.csv
2. Avalia todos os STL com os mesmos parâmetros de palheta/sopro.
3. Calcula:
   - geometria: comprimento, câmara, throat, volume
   - Helmholtz
   - fluxo, velocidade, Reynolds, pressão dinâmica
   - BLC: perda de camada limite, zonas mortas, transição throat-bore, assimetria
   - FFT/harmônicos e centróide espectral normalizado
   - IQB: Índice de Qualidade da Boquilha
   - BLC Score
   - NMI: Novo Mouthpiece Index, índice final para escolher a melhor candidata
4. Gera:
   - evaluations_all.csv
   - ranking_best_choices.csv
   - best_choice.json
   - best_choice_summary.txt
   - comparison_matrix.csv
   - copia o melhor STL para best_choice/

Instalação:
    pip install numpy pandas scipy trimesh

Uso básico:
    python evaluate_mouthpiece_designspace_batch_v2.py ^
      --variants_dir "variacoes_tenor_72" ^
      --out_dir "avaliacao_variacoes_tenor_72" ^
      --reed_type legere ^
      --reed 3 ^
      --tip_opening 1.10 ^
      --pressure 8750 ^
      --fundamental 220

Também aceita uma pasta qualquer com STL:
    python evaluate_mouthpiece_designspace_batch_v2.py --variants_dir "pasta_com_stl" --out_dir "avaliacao"

Observação:
Este avaliador é headless, isto é, não abre janela PyVista. Ele usa a mesma filosofia
do visualizador V4 BLC, mas roda em lote para centenas de STL.
"""

from __future__ import annotations

import argparse
import json
import shutil
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import trimesh
from scipy.fft import rfft, rfftfreq

try:
    from mouthpiece_instrument_classifier import classify_instrument, infer_reed_width_mm, default_fundamental_hz
except Exception:
    classify_instrument = None
    infer_reed_width_mm = None
    default_fundamental_hz = None


# ============================================================
# Constantes físicas
# ============================================================

RHO_AIR = 1.225
C_SOUND = 343.0
MU_AIR = 1.81e-5


REED_STRENGTH_FACTOR = {
    1.0: 0.60,
    1.5: 0.75,
    2.0: 0.88,
    2.5: 1.00,
    3.0: 1.15,
    3.5: 1.32,
    4.0: 1.52,
    4.5: 1.75,
    5.0: 2.00,
}


REED_LIBRARY = {
    "cane":      {"mass_g": 1.37, "E_gpa": 5.9,  "modal_freqs_hz": [786.27, 1157.53, 1767.41, 2266.02], "damping": [0.015, 0.011, 0.018, 0.012]},
    "rigotti":   {"mass_g": 1.37, "E_gpa": 5.9,  "modal_freqs_hz": [786.27, 1157.53, 1767.41, 2266.02], "damping": [0.015, 0.011, 0.018, 0.012]},
    "legere":    {"mass_g": 2.29, "E_gpa": 12.8, "modal_freqs_hz": [910.0, 1340.0, 2040.0, 2620.0], "damping": [0.018, 0.014, 0.020, 0.016]},
    "fibracell": {"mass_g": 2.23, "E_gpa": 5.23, "modal_freqs_hz": [760.0, 1120.0, 1710.0, 2190.0], "damping": [0.020, 0.016, 0.022, 0.018]},
    "venn":      {"mass_g": 3.16, "E_gpa": 6.7,  "modal_freqs_hz": [786.27, 1157.53, 1767.41, 2266.02], "damping": [0.015, 0.011, 0.018, 0.012]},
    "carbon":    {"mass_g": 2.77, "E_gpa": 30.1, "modal_freqs_hz": [1250.0, 1840.0, 2800.0, 3580.0], "damping": [0.012, 0.010, 0.015, 0.012]},
    "bari":      {"mass_g": 3.00, "E_gpa": 2.9,  "modal_freqs_hz": [590.0, 870.0, 1330.0, 1710.0], "damping": [0.022, 0.018, 0.024, 0.020]},
    "yamaha":    {"mass_g": 2.65, "E_gpa": 5.9,  "modal_freqs_hz": [790.0, 1160.0, 1770.0, 2270.0], "damping": [0.016, 0.012, 0.019, 0.014]},
    "hinoki":    {"mass_g": 2.84, "E_gpa": 6.8,  "modal_freqs_hz": [835.0, 1230.0, 1880.0, 2410.0], "damping": [0.017, 0.013, 0.020, 0.015]},
    "fibereed":  {"mass_g": 2.77, "E_gpa": 30.1, "modal_freqs_hz": [1250.0, 1840.0, 2800.0, 3580.0], "damping": [0.012, 0.010, 0.015, 0.012]},
}


# ============================================================
# Dataclasses
# ============================================================

@dataclass
class EvalConfig:
    reed_type: str = "legere"
    reed_strength: float = 3.0
    tip_opening_mm: float = 1.10
    reed_width_mm: float = 14.0
    active_length_mm: float = 28.0
    lip_damping: float = 1.0
    pressure_pa: Optional[float] = None
    fundamental_hz: float = 220.0
    fs: int = 50000
    duration: float = 0.25
    n_sections: int = 180
    velocity_clip_m_s: float = 120.0
    force_instrument: str = "auto"
    auto_reed_width_by_instrument: bool = False
    auto_fundamental_by_instrument: bool = False


# ============================================================
# Utilidades
# ============================================================

def stable_id(text: str) -> str:
    return hashlib.md5(str(text).encode("utf-8")).hexdigest()[:12]


def safe_norm(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v)
    return v if n < eps else v / n


def normalize_field(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx - mn < 1e-12:
        return np.zeros_like(x, dtype=float)
    return (x - mn) / (mx - mn)


def smooth_1d(y: np.ndarray, window: int = 7) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if len(y) < 3:
        return y
    window = int(max(3, window))
    if window % 2 == 0:
        window += 1
    pad = window // 2
    yp = np.pad(y, pad, mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(yp, kernel, mode="valid")


def safe_gradient(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if len(y) < 3:
        return np.zeros_like(y)
    try:
        return np.gradient(y, x)
    except Exception:
        return np.gradient(y)


def nearest_strength(value: float) -> float:
    allowed = np.array(sorted(REED_STRENGTH_FACTOR.keys()))
    return float(allowed[np.argmin(np.abs(allowed - value))])


def helmholtz_frequency(area_m2: float, volume_m3: float, neck_length_m: float) -> float:
    if area_m2 <= 0 or volume_m3 <= 0 or neck_length_m <= 0:
        return float("nan")
    return float((C_SOUND / (2.0 * np.pi)) * np.sqrt(area_m2 / (volume_m3 * neck_length_m)))


def helmholtz_gain(freq: float, fH: float, bandwidth: float = 160.0, gain: float = 0.75) -> float:
    if not np.isfinite(fH) or fH <= 0:
        return 1.0
    return float(1.0 + gain * np.exp(-0.5 * ((freq - fH) / bandwidth) ** 2))


# ============================================================
# Modelo modal da palheta
# ============================================================

class ReedModalModel:
    def __init__(self, config: EvalConfig):
        reed_type = config.reed_type.lower().strip()
        if reed_type not in REED_LIBRARY:
            raise ValueError(f"Tipo de palheta inválido: {reed_type}")

        self.config = config
        self.reed_type = reed_type
        self.data = REED_LIBRARY[reed_type]
        self.strength = nearest_strength(float(config.reed_strength))
        self.strength_factor = REED_STRENGTH_FACTOR[self.strength]

        self.tip_opening_m = config.tip_opening_mm * 1e-3
        self.width_m = config.reed_width_mm * 1e-3
        self.active_length_m = config.active_length_mm * 1e-3

        self.mass_total_kg = self.data["mass_g"] * 1e-3
        self.E_pa = self.data["E_gpa"] * 1e9

        base_freqs = np.array(self.data["modal_freqs_hz"], dtype=float)
        base_zeta = np.array(self.data["damping"], dtype=float)

        self.modal_freqs_hz = base_freqs * np.sqrt(self.strength_factor)
        self.zeta = base_zeta * config.lip_damping

        participation = np.array([0.24, 0.12, 0.08, 0.06])
        self.modal_masses_kg = self.mass_total_kg * participation
        self.modal_coupling = np.array([1.0, 0.35, 0.20, 0.12])

    def pressure_threshold_pa(self) -> float:
        return float(1800.0 * self.strength_factor + 450.0 * (self.tip_opening_m * 1000.0))

    def brightness_mass_factor(self) -> float:
        ref = REED_LIBRARY["cane"]["mass_g"] * 1e-3 * 0.24
        current = self.modal_masses_kg[0]
        return float(np.clip(ref / max(current, 1e-12), 0.55, 1.65))

    def frf(self, freqs_hz: np.ndarray) -> np.ndarray:
        H = np.zeros_like(freqs_hz, dtype=np.complex128)
        effective_area = self.width_m * self.active_length_m * 0.35

        for m, f_nat in enumerate(self.modal_freqs_hz):
            omega = 2.0 * np.pi * freqs_hz
            omega_n = 2.0 * np.pi * f_nat
            zeta = self.zeta[m]
            mass = max(self.modal_masses_kg[m], 1e-12)
            coupling = self.modal_coupling[m]
            numerator = effective_area * coupling / mass
            denominator = (omega_n**2 - omega**2) + 1j * (2.0 * zeta * omega_n * omega)
            H += numerator / denominator

        return H

    def simulate(self, pressure_pa: float, fs: int, duration: float, playing_f0: float):
        n = int(fs * duration)
        t = np.arange(n) / fs
        dt = 1.0 / fs

        nmodes = len(self.modal_freqs_hz)
        q = np.zeros((nmodes, n))
        qd = np.zeros((nmodes, n))

        p_threshold = self.pressure_threshold_pa()
        drive = max(0.0, pressure_pa - p_threshold)
        effective_area = self.width_m * self.active_length_m * 0.35

        for i in range(1, n):
            p_drive = drive * (
                0.55
                + 0.35 * np.sin(2.0 * np.pi * playing_f0 * t[i])
                + 0.10 * np.sin(2.0 * np.pi * 2.0 * playing_f0 * t[i])
            )
            for m in range(nmodes):
                omega = 2.0 * np.pi * self.modal_freqs_hz[m]
                zeta = self.zeta[m]
                mass = max(self.modal_masses_kg[m], 1e-12)
                force = p_drive * effective_area * self.modal_coupling[m]
                acc = (force / mass) - 2.0 * zeta * omega * qd[m, i - 1] - omega**2 * q[m, i - 1]
                qd[m, i] = qd[m, i - 1] + acc * dt
                q[m, i] = q[m, i - 1] + qd[m, i] * dt

        tip_disp = np.sum(q * self.modal_coupling[:, None], axis=0)
        tip_disp = np.clip(tip_disp, -0.25 * self.tip_opening_m, 0.92 * self.tip_opening_m)
        opening = np.maximum(self.tip_opening_m - tip_disp, 0.08 * self.tip_opening_m)
        area = opening * self.width_m

        return t, tip_disp, opening, area

    def summary(self) -> Dict[str, float]:
        return {
            "reed_type": self.reed_type,
            "reed_strength_used": self.strength,
            "reed_strength_factor": self.strength_factor,
            "reed_mass_total_g": self.mass_total_kg * 1000.0,
            "reed_E_gpa": self.E_pa / 1e9,
            "reed_active_length_mm": self.active_length_m * 1000.0,
            "reed_modal_freq_1_hz": float(self.modal_freqs_hz[0]),
            "reed_modal_freq_2_hz": float(self.modal_freqs_hz[1]),
            "reed_modal_freq_3_hz": float(self.modal_freqs_hz[2]),
            "reed_modal_freq_4_hz": float(self.modal_freqs_hz[3]),
            "reed_modal_mass_1_kg": float(self.modal_masses_kg[0]),
            "reed_brightness_mass_factor": self.brightness_mass_factor(),
        }


# ============================================================
# Geometria STL
# ============================================================

def load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        mesh = mesh.dump(concatenate=True)
    mesh.remove_unreferenced_vertices()
    if mesh.vertices.shape[0] == 0:
        raise ValueError("STL sem vértices.")
    return mesh


def estimate_axis(mesh: trimesh.Trimesh) -> np.ndarray:
    points = mesh.vertices
    X = points - points.mean(axis=0)
    _, _, vh = np.linalg.svd(X, full_matrices=False)
    axis = safe_norm(vh[0])

    proj = points @ axis
    pmin, pmax = proj.min(), proj.max()
    span = pmax - pmin
    th = max(span * 0.04, 1e-6)

    a_start = approximate_area_at(points, axis, pmin + th, th)
    a_end = approximate_area_at(points, axis, pmax - th, th)

    if a_end < a_start:
        axis = -axis
    return axis


def build_basis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    tmp = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(tmp, axis)) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    u = safe_norm(np.cross(axis, tmp))
    w = safe_norm(np.cross(axis, u))
    return u, w


def approximate_area_at(points: np.ndarray, axis: np.ndarray, position: float, thickness: float) -> float:
    proj = points @ axis
    sub = points[np.abs(proj - position) < thickness]
    if len(sub) < 10:
        return np.inf
    u, w = build_basis(axis)
    pts2 = np.column_stack([sub @ u, sub @ w])
    width = pts2[:, 0].max() - pts2[:, 0].min()
    height = pts2[:, 1].max() - pts2[:, 1].min()
    return float(width * height * 0.65)


def estimate_sections(mesh: trimesh.Trimesh, axis: np.ndarray, n_sections: int = 180) -> pd.DataFrame:
    points = mesh.vertices
    proj = points @ axis
    pmin, pmax = proj.min(), proj.max()
    span = max(pmax - pmin, 1e-12)
    positions = np.linspace(pmin, pmax, n_sections)
    thickness = span / n_sections

    u, w = build_basis(axis)

    rows = []
    for i, p in enumerate(positions):
        sub = points[np.abs(proj - p) < thickness]
        if len(sub) < 10:
            continue

        pts2 = np.column_stack([sub @ u, sub @ w])
        width = pts2[:, 0].max() - pts2[:, 0].min()
        height = pts2[:, 1].max() - pts2[:, 1].min()
        area = width * height * 0.65

        if np.isfinite(area) and area > 0:
            rows.append({
                "section_index": i,
                "x_normalized_tip_to_inside": (p - pmin) / span,
                "position_axis_mm": p,
                "area_mm2": area,
                "width_mm": width,
                "height_mm": height,
            })

    df = pd.DataFrame(rows)
    if len(df) < 5:
        raise ValueError("Poucas seções válidas.")
    return df


def geometry_and_blc_from_sections(sections: pd.DataFrame) -> Dict[str, float]:
    sec = sections.sort_values("x_normalized_tip_to_inside").copy()
    sx = sec["x_normalized_tip_to_inside"].to_numpy()
    x = sec["position_axis_mm"].to_numpy()
    area = sec["area_mm2"].to_numpy()

    area_smooth = smooth_1d(area, 9)
    length_mm = float(x.max() - x.min())
    throat_area = float(np.percentile(area, 5))
    chamber_area = float(np.percentile(area, 95))
    mean_area = float(np.mean(area))
    volume = float(np.trapz(area, x))

    idx = int(np.argmin(np.abs(area_smooth - throat_area)))
    x_throat = x[idx]
    mask = np.abs(x - x_throat) < max(3.0, 0.07 * length_mm)
    throat_length = float(max(3.0, np.ptp(x[mask]) if np.any(mask) else 8.0))
    fH = helmholtz_frequency(throat_area * 1e-6, volume * 1e-9, throat_length * 1e-3)

    # BLC proxies por seção
    d_area = np.abs(safe_gradient(area_smooth, sx))
    d2_area = np.abs(safe_gradient(d_area, sx))
    area_change = normalize_field(0.65 * d_area + 0.35 * d2_area)

    throat_idx = int(np.argmin(area_smooth))
    throat_x = float(sx[throat_idx])
    throat_zone = np.exp(-0.5 * ((sx - throat_x) / 0.12) ** 2)
    throat_transition = normalize_field(area_change * throat_zone)

    large_area = normalize_field(area_smooth)
    low_velocity = 1.0 - normalize_field(1.0 / np.maximum(area_smooth, 1e-6))
    mid_chamber = np.exp(-0.5 * ((sx - 0.48) / 0.28) ** 2)
    dead_zone = normalize_field(large_area * low_velocity * mid_chamber)

    bl_loss = normalize_field(
        0.55 * area_change +
        0.45 * normalize_field(1.0 / np.maximum(area_smooth, 1e-6))
    )

    rail_asym = normalize_field(
        np.abs(sec["width_mm"].to_numpy() / max(np.median(sec["width_mm"]), 1e-9) - smooth_1d(sec["width_mm"].to_numpy() / max(np.median(sec["width_mm"]), 1e-9), 9)) +
        0.6 * np.abs(sec["height_mm"].to_numpy() / max(np.median(sec["height_mm"]), 1e-9) - smooth_1d(sec["height_mm"].to_numpy() / max(np.median(sec["height_mm"]), 1e-9), 9))
    )

    metrics = {
        "length_mm": length_mm,
        "throat_area_mm2_p05": throat_area,
        "chamber_area_mm2_p95": chamber_area,
        "mean_area_mm2": mean_area,
        "cavity_volume_est_mm3": volume,
        "throat_length_mm": throat_length,
        "helmholtz_frequency_hz": fH,

        "boundary_layer_loss_mean": float(np.mean(bl_loss)),
        "boundary_layer_loss_p95": float(np.percentile(bl_loss, 95)),
        "dead_zone_mean": float(np.mean(dead_zone)),
        "dead_zone_p95": float(np.percentile(dead_zone, 95)),
        "throat_transition_mean": float(np.mean(throat_transition)),
        "throat_transition_p95": float(np.percentile(throat_transition, 95)),
        "rail_asymmetry_mean": float(np.mean(rail_asym)),
        "rail_asymmetry_p95": float(np.percentile(rail_asym, 95)),
    }

    metrics.update(compute_blc_score(metrics))
    return metrics


# ============================================================
# Índices
# ============================================================

def compute_blc_score(metrics: Dict[str, float]) -> Dict[str, float]:
    bl = float(metrics.get("boundary_layer_loss_mean", np.nan))
    dz = float(metrics.get("dead_zone_mean", np.nan))
    tt = float(metrics.get("throat_transition_mean", np.nan))
    ra = float(metrics.get("rail_asymmetry_mean", np.nan))

    vals = []
    for v in [bl, dz, tt, ra]:
        vals.append(0.0 if not np.isfinite(v) else float(np.clip(v, 0.0, 1.0)))
    bl, dz, tt, ra = vals

    score = 100.0 * (
        0.35 * (1.0 - bl) +
        0.25 * (1.0 - dz) +
        0.25 * (1.0 - tt) +
        0.15 * (1.0 - ra)
    )

    return {
        "blc_score": float(score),
        "blc_boundary_layer_component": float(1.0 - bl),
        "blc_dead_zone_component": float(1.0 - dz),
        "blc_throat_transition_component": float(1.0 - tt),
        "blc_rail_symmetry_component": float(1.0 - ra),
    }


def compute_iqb_index(metrics: Dict[str, float]) -> Dict[str, float]:
    fH = float(metrics.get("helmholtz_frequency_hz", np.nan))
    mean_flow = float(metrics.get("mean_flow_l_s", np.nan))
    mean_re = float(metrics.get("mean_reynolds", np.nan))
    mean_vel = float(metrics.get("mean_velocity_m_s", np.nan))
    max_vel = float(metrics.get("max_velocity_m_s", np.nan))
    sc45 = float(metrics.get("spectral_centroid_45_normalized", np.nan))

    H = np.exp(-0.5 * ((fH - 350.0) / 180.0) ** 2) if np.isfinite(fH) else 0.0
    F = np.exp(-0.5 * ((mean_flow - 1.20) / 0.65) ** 2) if np.isfinite(mean_flow) else 0.0
    T = np.exp(-0.5 * ((mean_re - 75000.0) / 55000.0) ** 2) if np.isfinite(mean_re) else 0.0
    R = np.clip(mean_vel / max_vel, 0.0, 1.0) if np.isfinite(mean_vel) and np.isfinite(max_vel) and max_vel > 0 else 0.0
    S = np.exp(-0.5 * ((sc45 - 9.5) / 2.5) ** 2) if np.isfinite(sc45) else 0.0

    score = 100.0 * (0.30 * H + 0.25 * F + 0.20 * T + 0.15 * R + 0.10 * S)

    return {
        "iqb_score": float(score),
        "iqb_H_helmholtz": float(np.clip(H, 0.0, 1.0)),
        "iqb_F_fluxo": float(np.clip(F, 0.0, 1.0)),
        "iqb_T_turbulencia": float(np.clip(T, 0.0, 1.0)),
        "iqb_R_regularidade": float(np.clip(R, 0.0, 1.0)),
        "iqb_S_espectral": float(np.clip(S, 0.0, 1.0)),
    }


def compute_printability_score(metrics: Dict[str, float]) -> Dict[str, float]:
    """
    Printability Score heurístico para FDM.
    Usa apenas métricas disponíveis no avaliador headless.
    Não substitui análise real de fatiador, mas ajuda a evitar candidatos extremos.
    """
    throat = float(metrics.get("throat_area_mm2_p05", np.nan))
    volume = float(metrics.get("cavity_volume_est_mm3", np.nan))
    length = float(metrics.get("length_mm", np.nan))
    transition = float(metrics.get("throat_transition_mean", np.nan))
    rail = float(metrics.get("rail_asymmetry_mean", np.nan))

    # garganta muito pequena tende a ser difícil de imprimir/limpar/vedar em FDM.
    throat_score = 0.5 if not np.isfinite(throat) else float(np.clip((throat - 2.0) / 18.0, 0.0, 1.0))
    # volumes muito pequenos ou exagerados podem ser problemáticos.
    volume_score = 0.5 if not np.isfinite(volume) else float(np.exp(-0.5 * ((volume - 22000.0) / 18000.0) ** 2))
    # comprimentos extremos aumentam empenamento ou instabilidade.
    length_score = 0.5 if not np.isfinite(length) else float(np.exp(-0.5 * ((length - 105.0) / 30.0) ** 2))
    transition_score = 0.5 if not np.isfinite(transition) else float(1.0 - np.clip(transition, 0.0, 1.0))
    rail_score = 0.5 if not np.isfinite(rail) else float(1.0 - np.clip(rail, 0.0, 1.0))

    ps = 100.0 * (0.25 * throat_score + 0.20 * volume_score + 0.15 * length_score + 0.20 * transition_score + 0.20 * rail_score)
    return {
        "printability_score": float(ps),
        "printability_throat_component": throat_score,
        "printability_volume_component": volume_score,
        "printability_length_component": length_score,
        "printability_transition_component": transition_score,
        "printability_rail_component": rail_score,
    }

def compute_new_mouthpiece_index(metrics: Dict[str, float], original_metrics: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """
    NMI: índice final para escolher a melhor candidata para nova boquilha.

    Combina:
    - IQB: qualidade acústica/aerodinâmica geral
    - BLC: suavidade funcional e baixa perda
    - Harmonicidade: centróide espectral útil
    - Eficiência de sopro: fluxo moderado com Reynolds controlado
    - Penalização por alteração extrema em relação ao original, quando disponível

    Escala: 0 a 100.
    """
    iqb = float(metrics.get("iqb_score", 0.0)) / 100.0
    blc = float(metrics.get("blc_score", 0.0)) / 100.0

    sc45 = float(metrics.get("spectral_centroid_45_normalized", np.nan))
    spectral_balance = np.exp(-0.5 * ((sc45 - 9.5) / 2.2) ** 2) if np.isfinite(sc45) else 0.5

    re = float(metrics.get("mean_reynolds", np.nan))
    re_eff = np.exp(-0.5 * ((re - 75000.0) / 50000.0) ** 2) if np.isfinite(re) else 0.5

    flow = float(metrics.get("mean_flow_l_s", np.nan))
    flow_eff = np.exp(-0.5 * ((flow - 1.15) / 0.55) ** 2) if np.isfinite(flow) else 0.5

    printability = float(metrics.get("printability_score", 50.0)) / 100.0

    stability_bonus = 0.5
    if original_metrics:
        # Evita escolher uma variante ótima matematicamente, mas geométrica demais.
        cols = ["length_mm", "throat_area_mm2_p05", "chamber_area_mm2_p95", "cavity_volume_est_mm3", "helmholtz_frequency_hz"]
        diffs = []
        for c in cols:
            a = float(metrics.get(c, np.nan))
            b = float(original_metrics.get(c, np.nan))
            if np.isfinite(a) and np.isfinite(b) and abs(b) > 1e-9:
                diffs.append(abs(a - b) / abs(b))
        if diffs:
            mean_rel_change = float(np.mean(diffs))
            stability_bonus = float(np.exp(-0.5 * (mean_rel_change / 0.35) ** 2))

    nmi = 100.0 * (
        0.30 * iqb +
        0.22 * blc +
        0.13 * spectral_balance +
        0.10 * re_eff +
        0.10 * flow_eff +
        0.10 * printability +
        0.05 * stability_bonus
    )

    return {
        "nmi_score": float(nmi),
        "nmi_iqb_component": float(iqb),
        "nmi_blc_component": float(blc),
        "nmi_spectral_component": float(spectral_balance),
        "nmi_reynolds_component": float(re_eff),
        "nmi_flow_component": float(flow_eff),
        "nmi_printability_component": float(printability),
        "nmi_geometry_stability_component": float(stability_bonus),
    }


# ============================================================
# Simulação acústica
# ============================================================

def synthesize_sound(flow: np.ndarray, reed: ReedModalModel, f0: float, fs: int, fH: float) -> Tuple[np.ndarray, np.ndarray]:
    t = np.arange(len(flow)) / fs
    signal = np.zeros_like(t)

    flow_norm = flow / max(np.max(np.abs(flow)), 1e-12)
    mass_brightness = reed.brightness_mass_factor()

    for k in range(1, 46):
        freq = k * f0
        amp = (1.0 / k) * (1.0 + 0.025 * k * mass_brightness)
        amp *= helmholtz_gain(freq, fH)
        H = reed.frf(np.array([freq]))[0]
        reed_gain = 1.0 + 0.25 * np.log10(1.0 + abs(H) / 1e-5)
        reed_gain = float(np.clip(reed_gain, 0.55, 2.0))
        amp *= reed_gain
        signal += amp * np.sin(2.0 * np.pi * freq * t)

    signal *= flow_norm
    max_abs = np.max(np.abs(signal))
    if max_abs > 0:
        signal /= max_abs
    return t, signal


def stationary_part_by_energy(signal: np.ndarray) -> np.ndarray:
    e = np.cumsum(signal ** 2)
    if e[-1] <= 0:
        return signal
    en = e / e[-1]
    mask = (en >= 0.05) & (en <= 0.95)
    return signal[mask] if np.sum(mask) > 10 else signal


def fft_analysis(signal: np.ndarray, fs: int) -> Tuple[np.ndarray, np.ndarray]:
    amp = np.abs(rfft(signal))
    freqs = rfftfreq(len(signal), 1.0 / fs)
    if np.max(amp) > 0:
        amp /= np.max(amp)
    return freqs, amp


def harmonic_table(freqs: np.ndarray, amp: np.ndarray, fundamental_hz: float, n_harmonics: int = 45, tol: float = 20.0) -> pd.DataFrame:
    rows = []
    for k in range(1, n_harmonics + 1):
        target = k * fundamental_hz
        mask = (freqs >= target - tol) & (freqs <= target + tol)
        if np.any(mask):
            lf = freqs[mask]
            la = amp[mask]
            idx = int(np.argmax(la))
            rows.append({
                "harmonic": k,
                "target_frequency_hz": float(target),
                "detected_frequency_hz": float(lf[idx]),
                "amplitude": float(la[idx]),
            })
    return pd.DataFrame(rows)


def spectral_centroid_45(harmonics: pd.DataFrame, fundamental_hz: float) -> float:
    if harmonics.empty:
        return float("nan")
    df = harmonics.head(45)
    A = df["amplitude"].to_numpy()
    f = df["detected_frequency_hz"].to_numpy()
    if np.sum(A) <= 0:
        return float("nan")
    return float((np.sum(A * f) / np.sum(A)) / fundamental_hz)


# ============================================================
# Avaliação de um STL
# ============================================================

def evaluate_stl(stl_path: Path, config: EvalConfig, original_metrics: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    mesh = load_mesh(stl_path)
    axis = estimate_axis(mesh)
    sections = estimate_sections(mesh, axis, config.n_sections)
    geom = geometry_and_blc_from_sections(sections)

    bounds = mesh.bounds
    bbox_dims = np.asarray(bounds[1] - bounds[0], dtype=float)
    bbox_sorted = np.sort(bbox_dims)
    geom.update({
        "bbox_x_mm": float(bbox_dims[0]),
        "bbox_y_mm": float(bbox_dims[1]),
        "bbox_z_mm": float(bbox_dims[2]),
        "bbox_min_dim_mm": float(bbox_sorted[0]),
        "bbox_mid_dim_mm": float(bbox_sorted[1]),
        "bbox_max_dim_mm": float(bbox_sorted[2]),
        "width_height_ratio": float(sections["width_mm"].median() / max(sections["height_mm"].median(), 1e-9)),
    })

    if classify_instrument is not None:
        inst_info = classify_instrument(stl_path.name, geom, force_instrument=config.force_instrument)
    else:
        inst_info = {"instrument": "unknown", "instrument_confidence": 0.0, "instrument_method": "classifier_unavailable"}

    if config.auto_reed_width_by_instrument and infer_reed_width_mm is not None:
        config = EvalConfig(**{**asdict(config), "reed_width_mm": infer_reed_width_mm(inst_info.get("instrument"), config.reed_width_mm)})
    if config.auto_fundamental_by_instrument and default_fundamental_hz is not None:
        config = EvalConfig(**{**asdict(config), "fundamental_hz": default_fundamental_hz(inst_info.get("instrument"), config.fundamental_hz)})

    reed = ReedModalModel(config)
    p0 = reed.pressure_threshold_pa()
    pressure = float(config.pressure_pa) if config.pressure_pa is not None else p0 * 1.75

    t, tip_disp, opening, reed_area = reed.simulate(
        pressure_pa=pressure,
        fs=config.fs,
        duration=config.duration,
        playing_f0=config.fundamental_hz,
    )

    velocity_tip = 0.65 * np.sqrt(2.0 * pressure / RHO_AIR)
    flow = reed_area * velocity_tip

    # Campo local aproximado por seções.
    local_area_m2 = np.maximum(sections["area_mm2"].to_numpy() * 1e-6, 1e-12)
    mean_area_m2 = float(np.mean(local_area_m2))
    velocity_local = velocity_tip * (mean_area_m2 / local_area_m2)
    velocity_local = np.clip(velocity_local, 0.0, config.velocity_clip_m_s)

    hydraulic_diameter_m = 2.0 * np.sqrt(local_area_m2 / np.pi)
    reynolds = RHO_AIR * velocity_local * hydraulic_diameter_m / MU_AIR
    dynamic_pressure = 0.5 * RHO_AIR * velocity_local**2

    ts, signal = synthesize_sound(flow, reed, config.fundamental_hz, config.fs, geom["helmholtz_frequency_hz"])
    signal_stat = stationary_part_by_energy(signal)
    freqs, amp = fft_analysis(signal_stat, config.fs)
    harmonics = harmonic_table(freqs, amp, config.fundamental_hz)
    sc45 = spectral_centroid_45(harmonics, config.fundamental_hz)

    result = {
        "run_id": stable_id(str(stl_path.resolve())),
        "stl_file": str(stl_path),
        "stl_name": stl_path.name,
        **inst_info,
        "reed_type": config.reed_type,
        "reed_strength": config.reed_strength,
        "tip_opening_mm": config.tip_opening_mm,
        "pressure_threshold_pa": p0,
        "pressure_used_pa": pressure,
        "fundamental_hz": config.fundamental_hz,
        "velocity_tip_m_s": float(velocity_tip),
        "mean_velocity_m_s": float(np.mean(velocity_local)),
        "max_velocity_m_s": float(np.max(velocity_local)),
        "mean_dynamic_pressure_pa": float(np.mean(dynamic_pressure)),
        "max_dynamic_pressure_pa": float(np.max(dynamic_pressure)),
        "mean_reynolds": float(np.mean(reynolds)),
        "max_reynolds": float(np.max(reynolds)),
        "mean_flow_l_s": float(np.mean(flow) * 1000.0),
        "max_flow_l_s": float(np.max(flow) * 1000.0),
        "mean_opening_mm": float(np.mean(opening) * 1000.0),
        "min_opening_mm": float(np.min(opening) * 1000.0),
        "max_tip_displacement_mm": float(np.max(tip_disp) * 1000.0),
        "spectral_centroid_45_normalized": sc45,
        **geom,
        **reed.summary(),
    }

    result.update(compute_iqb_index(result))
    result.update(compute_printability_score(result))
    result.update(compute_new_mouthpiece_index(result, original_metrics=original_metrics))

    return result


# ============================================================
# Entrada de variantes
# ============================================================

def discover_stls(variants_dir: Path) -> pd.DataFrame:
    """
    Descobre STL em três formatos:
    1) raiz com master_manifest_variants.csv gerado pelo designspace v2;
    2) pasta única com manifest_variants.csv, original/ e variants/;
    3) pasta qualquer contendo STL.
    """
    variants_dir = Path(variants_dir)
    rows = []

    master = variants_dir / "master_manifest_variants.csv"
    manifests = []
    if master.exists():
        master_df = pd.read_csv(master)
        for _, row in master_df.iterrows():
            p = Path(str(row.get("variant_stl", "")))
            if not p.exists():
                p = variants_dir / Path(str(row.get("variant_stl", ""))).name
            if p.exists():
                meta = row.to_dict()
                meta.update({
                    "stl_path": p,
                    "variant_type": "variant",
                    "mouthpiece_id": row.get("mouthpiece_id", Path(str(row.get("source_stl", ""))).stem),
                    "source_name": row.get("source_name", Path(str(row.get("source_stl", ""))).name),
                })
                rows.append(meta)
        # adiciona originais de cada subpasta
        for d in sorted([x for x in variants_dir.iterdir() if x.is_dir()]):
            for p in sorted((d / "original").glob("*.stl")):
                rows.insert(0, {
                    "stl_path": p,
                    "variant_type": "original",
                    "mouthpiece_id": d.name,
                    "source_name": p.name,
                    "operation_1": "original",
                    "operation_group_1": "original",
                    "percent_1": 0,
                    "operation_2": "",
                    "operation_group_2": "",
                    "percent_2": "",
                    "combination_type": "original",
                    "variant_notes": "STL original sem deformação.",
                    "notes": "STL original sem deformação.",
                })
    elif (variants_dir / "manifest_variants.csv").exists():
        manifests = [variants_dir / "manifest_variants.csv"]
    else:
        manifests = sorted(variants_dir.rglob("manifest_variants.csv"))

    for manifest in manifests:
        base_dir = manifest.parent
        mdf = pd.read_csv(manifest)
        for _, row in mdf.iterrows():
            p = Path(str(row.get("variant_stl", "")))
            if not p.exists():
                p = base_dir / "variants" / Path(str(row.get("variant_stl", ""))).name
            if p.exists():
                meta = row.to_dict()
                meta.update({
                    "stl_path": p,
                    "variant_type": "variant",
                    "mouthpiece_id": row.get("mouthpiece_id", base_dir.name),
                    "source_name": row.get("source_name", Path(str(row.get("source_stl", ""))).name),
                })
                rows.append(meta)
        for p in sorted((base_dir / "original").glob("*.stl")):
            rows.insert(0, {
                "stl_path": p,
                "variant_type": "original",
                "mouthpiece_id": base_dir.name,
                "source_name": p.name,
                "operation_1": "original",
                "operation_group_1": "original",
                "percent_1": 0,
                "operation_2": "",
                "operation_group_2": "",
                "percent_2": "",
                "combination_type": "original",
                "variant_notes": "STL original sem deformação.",
                "notes": "STL original sem deformação.",
            })

    if not rows:
        for p in sorted(variants_dir.rglob("*.stl")):
            vtype = "original" if "original" in [x.lower() for x in p.parts] else "variant"
            rows.append({
                "stl_path": p,
                "variant_type": vtype,
                "mouthpiece_id": p.parent.parent.name if p.parent.name in ["original", "variants"] else "unknown",
                "source_name": p.name,
                "operation_1": "original" if vtype == "original" else "unknown",
                "operation_group_1": "original" if vtype == "original" else "unknown",
                "percent_1": 0 if vtype == "original" else "",
                "operation_2": "",
                "operation_group_2": "",
                "percent_2": "",
                "combination_type": vtype,
                "variant_notes": "",
            })

    if not rows:
        raise FileNotFoundError(f"Nenhum STL encontrado em {variants_dir}")

    df = pd.DataFrame(rows)
    df["stl_path"] = df["stl_path"].astype(str)
    df = df.drop_duplicates(subset=["stl_path", "variant_type", "mouthpiece_id"], keep="first")
    return df

def make_comparison_matrix(df: pd.DataFrame) -> pd.DataFrame:
    selected = [
        "instrument", "instrument_confidence", "instrument_method", "mouthpiece_id", "source_name", "stl_name", "variant_type",
        "operation_1", "operation_group_1", "percent_1", "operation_2", "operation_group_2", "percent_2",
        "nmi_score", "iqb_score", "blc_score", "printability_score",
        "helmholtz_frequency_hz", "mean_flow_l_s", "mean_velocity_m_s",
        "mean_reynolds", "spectral_centroid_45_normalized",
        "boundary_layer_loss_mean", "dead_zone_mean",
        "throat_transition_mean", "rail_asymmetry_mean",
        "throat_area_mm2_p05", "chamber_area_mm2_p95", "cavity_volume_est_mm3",
    ]
    selected = [c for c in selected if c in df.columns]
    return df[selected].sort_values("nmi_score", ascending=False)


def classify_candidate(row: pd.Series) -> str:
    nmi = float(row.get("nmi_score", 0))
    iqb = float(row.get("iqb_score", 0))
    blc = float(row.get("blc_score", 0))

    if nmi >= 85 and iqb >= 70 and blc >= 70:
        return "excelente_candidata_para_prototipo"
    if nmi >= 75:
        return "forte_candidata_para_nova_boquilha"
    if nmi >= 65:
        return "boa_candidata_requer_validacao"
    if nmi >= 50:
        return "regular_nao_prioritaria"
    return "descartar_ou_retrabalhar"


def write_best_summary(out_dir: Path, best: pd.Series, original: Optional[pd.Series]) -> None:
    lines = []
    lines.append("MELHOR CANDIDATA PARA NOVA BOQUILHA")
    lines.append("=" * 44)
    lines.append(f"Arquivo: {best.get('stl_name')}")
    lines.append(f"Caminho: {best.get('stl_file')}")
    lines.append(f"Operação: {best.get('operation_1')} {best.get('percent_1')}%")
    if str(best.get("operation_2", "")).strip():
        lines.append(f"Operação 2: {best.get('operation_2')} {best.get('percent_2')}%")
    lines.append("")
    lines.append(f"NMI final: {best.get('nmi_score'):.2f}")
    lines.append(f"IQB: {best.get('iqb_score'):.2f}")
    lines.append(f"BLC: {best.get('blc_score'):.2f}")
    if 'printability_score' in best:
        lines.append(f"Printability: {best.get('printability_score'):.2f}")
    lines.append(f"Classificação: {best.get('candidate_class')}")
    lines.append("")
    lines.append("Métricas principais:")
    for col in [
        "helmholtz_frequency_hz",
        "mean_flow_l_s",
        "mean_velocity_m_s",
        "mean_reynolds",
        "spectral_centroid_45_normalized",
        "boundary_layer_loss_mean",
        "dead_zone_mean",
        "throat_transition_mean",
        "rail_asymmetry_mean",
        "throat_area_mm2_p05",
        "chamber_area_mm2_p95",
        "cavity_volume_est_mm3",
    ]:
        if col in best:
            lines.append(f"- {col}: {best[col]}")

    if original is not None:
        lines.append("")
        lines.append("Comparação com original:")
        for col in ["nmi_score", "iqb_score", "blc_score", "helmholtz_frequency_hz", "mean_flow_l_s", "mean_reynolds"]:
            if col in best and col in original:
                try:
                    delta = float(best[col]) - float(original[col])
                    lines.append(f"- {col}: original={float(original[col]):.4f} | melhor={float(best[col]):.4f} | delta={delta:.4f}")
                except Exception:
                    pass

    (out_dir / "best_choice_summary.txt").write_text("\n".join(lines), encoding="utf-8")


# ============================================================
# Main
# ============================================================

def build_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument("--variants_dir", required=True, help="Pasta do design space: pode conter master_manifest_variants.csv ou subpastas com manifest_variants.csv.")
    parser.add_argument("--out_dir", required=True, help="Pasta de saída da avaliação.")

    parser.add_argument("--reed_type", default="legere", choices=list(REED_LIBRARY.keys()))
    parser.add_argument("--reed", type=float, default=3.0)
    parser.add_argument("--tip_opening", type=float, default=1.10)
    parser.add_argument("--reed_width", type=float, default=14.0)
    parser.add_argument("--active_length", type=float, default=28.0)
    parser.add_argument("--lip_damping", type=float, default=1.0)
    parser.add_argument("--pressure", type=float, default=None)
    parser.add_argument("--fundamental", type=float, default=220.0)
    parser.add_argument("--fs", type=int, default=50000)
    parser.add_argument("--duration", type=float, default=0.25)
    parser.add_argument("--n_sections", type=int, default=180)
    parser.add_argument("--velocity_clip", type=float, default=120.0)
    parser.add_argument("--force_instrument", default="auto", help="auto, tenor_sax, alto_sax, baritone_sax, clarinet, bass_clarinet, contrabass_clarinet etc.")
    parser.add_argument("--auto_reed_width_by_instrument", action="store_true", help="Ajusta reed_width_mm automaticamente conforme instrumento classificado.")
    parser.add_argument("--auto_fundamental_by_instrument", action="store_true", help="Ajusta fundamental_hz automaticamente conforme instrumento classificado.")
    parser.add_argument("--group_rank_by_instrument", action="store_true", help="Gera ranking também separado por instrumento.")

    parser.add_argument("--top_n", type=int, default=20)
    parser.add_argument("--copy_best", action="store_true", help="Copia o melhor STL para best_choice/.")

    return parser


def main():
    args = build_parser().parse_args()

    variants_dir = Path(args.variants_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = EvalConfig(
        reed_type=args.reed_type,
        reed_strength=args.reed,
        tip_opening_mm=args.tip_opening,
        reed_width_mm=args.reed_width,
        active_length_mm=args.active_length,
        lip_damping=args.lip_damping,
        pressure_pa=args.pressure,
        fundamental_hz=args.fundamental,
        fs=args.fs,
        duration=args.duration,
        n_sections=args.n_sections,
        velocity_clip_m_s=args.velocity_clip,
        force_instrument=args.force_instrument,
        auto_reed_width_by_instrument=args.auto_reed_width_by_instrument,
        auto_fundamental_by_instrument=args.auto_fundamental_by_instrument,
    )

    stl_df = discover_stls(variants_dir)
    rows = []
    original_metrics_by_id: Dict[str, Dict[str, float]] = {}

    # Avalia originais por boquilha, para estabilidade geométrica correta.
    for mouthpiece_id, group in stl_df.groupby("mouthpiece_id", dropna=False):
        original_rows = group[group["variant_type"] == "original"]
        if len(original_rows) > 0:
            meta_row = original_rows.iloc[0]
            stl_path = Path(meta_row["stl_path"])
            print(f"[ORIGINAL:{mouthpiece_id}] {stl_path.name}")
            try:
                metrics = evaluate_stl(stl_path, config)
                original_metrics_by_id[str(mouthpiece_id)] = metrics
                meta = meta_row.to_dict(); meta["stl_path"] = str(meta["stl_path"])
                rows.append({**meta, **metrics})
            except Exception as e:
                meta = meta_row.to_dict(); meta["stl_path"] = str(meta["stl_path"])
                rows.append({**meta, "error": str(e), "nmi_score": np.nan, "iqb_score": np.nan, "blc_score": np.nan})

    # Avalia variantes.
    for _, meta_row in stl_df.iterrows():
        if meta_row.get("variant_type") == "original":
            continue
        stl_path = Path(meta_row["stl_path"])
        mouthpiece_id = str(meta_row.get("mouthpiece_id", "unknown"))
        print(f"[AVALIANDO:{mouthpiece_id}] {stl_path.name}")
        try:
            metrics = evaluate_stl(stl_path, config, original_metrics=original_metrics_by_id.get(mouthpiece_id))
            meta = meta_row.to_dict(); meta["stl_path"] = str(meta["stl_path"])
            rows.append({**meta, **metrics})
        except Exception as e:
            meta = meta_row.to_dict(); meta["stl_path"] = str(meta["stl_path"])
            rows.append({**meta, "error": str(e), "nmi_score": np.nan, "iqb_score": np.nan, "blc_score": np.nan})

    df = pd.DataFrame(rows)
    if "nmi_score" not in df.columns or df["nmi_score"].notna().sum() == 0:
        raise RuntimeError("Nenhuma variante foi avaliada com sucesso.")

    df["candidate_class"] = df.apply(classify_candidate, axis=1)
    df = df.sort_values("nmi_score", ascending=False)

    evaluations_csv = out_dir / "evaluations_all.csv"
    ranking_csv = out_dir / "ranking_best_choices.csv"
    matrix_csv = out_dir / "comparison_matrix.csv"
    per_mouthpiece_csv = out_dir / "best_by_mouthpiece.csv"
    improvement_csv = out_dir / "improvement_vs_original.csv"
    best_by_instrument_csv = out_dir / "best_by_instrument.csv"
    instrument_summary_csv = out_dir / "instrument_classification_summary.csv"

    df.to_csv(evaluations_csv, index=False, encoding="utf-8-sig")
    df.head(args.top_n).to_csv(ranking_csv, index=False, encoding="utf-8-sig")
    make_comparison_matrix(df).to_csv(matrix_csv, index=False, encoding="utf-8-sig")

    best_by = df.dropna(subset=["nmi_score"]).sort_values("nmi_score", ascending=False).groupby("mouthpiece_id", as_index=False).head(1)
    best_by.to_csv(per_mouthpiece_csv, index=False, encoding="utf-8-sig")

    if "instrument" in df.columns:
        best_inst = df.dropna(subset=["nmi_score"]).sort_values("nmi_score", ascending=False).groupby("instrument", as_index=False).head(1)
        best_inst.to_csv(best_by_instrument_csv, index=False, encoding="utf-8-sig")
        inst_summary = df.groupby("instrument", dropna=False).agg(
            n=("stl_name", "count"),
            mean_nmi=("nmi_score", "mean"),
            max_nmi=("nmi_score", "max"),
            mean_confidence=("instrument_confidence", "mean"),
        ).reset_index().sort_values("max_nmi", ascending=False)
        inst_summary.to_csv(instrument_summary_csv, index=False, encoding="utf-8-sig")

    # Comparativo com original por boquilha.
    imp_rows = []
    for mid, group in df.groupby("mouthpiece_id", dropna=False):
        orig = group[group["variant_type"] == "original"]
        best = group.dropna(subset=["nmi_score"]).sort_values("nmi_score", ascending=False).head(1)
        if len(orig) and len(best):
            o = orig.iloc[0]; b = best.iloc[0]
            rec = {"mouthpiece_id": mid, "original_stl": o.get("stl_name"), "best_stl": b.get("stl_name")}
            for col in ["nmi_score", "iqb_score", "blc_score", "printability_score", "helmholtz_frequency_hz", "mean_flow_l_s", "mean_reynolds", "spectral_centroid_45_normalized"]:
                try:
                    rec[f"original_{col}"] = float(o.get(col, np.nan))
                    rec[f"best_{col}"] = float(b.get(col, np.nan))
                    rec[f"delta_{col}"] = rec[f"best_{col}"] - rec[f"original_{col}"]
                except Exception:
                    pass
            imp_rows.append(rec)
    pd.DataFrame(imp_rows).to_csv(improvement_csv, index=False, encoding="utf-8-sig")

    best = df.dropna(subset=["nmi_score"]).iloc[0]
    best_json = out_dir / "best_choice.json"
    best_json.write_text(json.dumps(best.to_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    orig_candidates = df[(df["variant_type"] == "original") & (df["mouthpiece_id"] == best.get("mouthpiece_id"))]
    original_series = orig_candidates.iloc[0] if len(orig_candidates) else None
    write_best_summary(out_dir, best, original_series)

    if args.copy_best:
        best_dir = out_dir / "best_choice"
        best_dir.mkdir(exist_ok=True)
        best_src = Path(best["stl_file"])
        if best_src.exists():
            shutil.copy2(best_src, best_dir / best_src.name)

    print("\n===== AVALIAÇÃO CONCLUÍDA =====")
    print(f"Total avaliado: {len(df)}")
    print(f"Melhor STL: {best.get('stl_name')}")
    print(f"NMI: {best.get('nmi_score'):.2f}")
    print(f"IQB: {best.get('iqb_score'):.2f}")
    print(f"BLC: {best.get('blc_score'):.2f}")
    print(f"Printability: {best.get('printability_score', np.nan):.2f}")
    print(f"Classe: {best.get('candidate_class')}")
    print("\nArquivos:")
    extra_paths = [evaluations_csv, ranking_csv, matrix_csv, per_mouthpiece_csv, improvement_csv]
    if "instrument" in df.columns:
        extra_paths += [best_by_instrument_csv, instrument_summary_csv]
    extra_paths += [best_json, out_dir / "best_choice_summary.txt"]
    for p in extra_paths:
        print(p)


if __name__ == "__main__":
    main()
