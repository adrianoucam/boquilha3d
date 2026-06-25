# -*- coding: utf-8 -*-
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq

RHO_AIR = 1.225
MU_AIR = 1.81e-5

def helmholtz_gain(freq, fH, bandwidth=160.0, gain=0.75):
    if not np.isfinite(fH) or fH <= 0:
        return 1.0
    return float(1.0 + gain * np.exp(-0.5 * ((freq - fH) / bandwidth) ** 2))

def synthesize_sound(flow, reed, f0, fs, fH):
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
        amp *= float(np.clip(reed_gain, 0.55, 2.0))
        signal += amp * np.sin(2.0 * np.pi * freq * t)
    signal *= flow_norm
    mx = np.max(np.abs(signal))
    if mx > 0:
        signal /= mx
    return t, signal

def stationary_part_by_energy(signal):
    e = np.cumsum(signal ** 2)
    if e[-1] <= 0:
        return signal
    en = e / e[-1]
    mask = (en >= 0.05) & (en <= 0.95)
    return signal[mask] if np.sum(mask) > 10 else signal

def fft_analysis(signal, fs):
    amp = np.abs(rfft(signal))
    freqs = rfftfreq(len(signal), 1.0 / fs)
    if np.max(amp) > 0:
        amp /= np.max(amp)
    return freqs, amp

def harmonic_table(freqs, amp, fundamental_hz, n_harmonics=45, tol=20.0):
    rows = []
    for k in range(1, n_harmonics + 1):
        target = k * fundamental_hz
        mask = (freqs >= target - tol) & (freqs <= target + tol)
        if np.any(mask):
            lf, la = freqs[mask], amp[mask]
            idx = int(np.argmax(la))
            rows.append({"harmonic": k, "target_frequency_hz": float(target), "detected_frequency_hz": float(lf[idx]), "amplitude": float(la[idx])})
    return pd.DataFrame(rows)

def spectral_centroid_45(harmonics, fundamental_hz):
    if harmonics.empty:
        return float("nan")
    A = harmonics["amplitude"].to_numpy()
    f = harmonics["detected_frequency_hz"].to_numpy()
    if np.sum(A) <= 0:
        return float("nan")
    return float((np.sum(A * f) / np.sum(A)) / fundamental_hz)

def compute_blc_score(m):
    bl = float(np.clip(m.get("boundary_layer_loss_mean", 0.5), 0, 1))
    dz = float(np.clip(m.get("dead_zone_mean", 0.5), 0, 1))
    tt = float(np.clip(m.get("throat_transition_mean", 0.5), 0, 1))
    ra = float(np.clip(m.get("rail_asymmetry_mean", 0.5), 0, 1))
    score = 100.0 * (0.35 * (1 - bl) + 0.25 * (1 - dz) + 0.25 * (1 - tt) + 0.15 * (1 - ra))
    return {
        "blc_score": float(score),
        "blc_boundary_layer_component": 1 - bl,
        "blc_dead_zone_component": 1 - dz,
        "blc_throat_transition_component": 1 - tt,
        "blc_rail_symmetry_component": 1 - ra,
    }

def gaussian(x, target, sigma):
    return float(np.exp(-0.5 * ((x - target) / sigma) ** 2)) if np.isfinite(x) else 0.5

def compute_iqb_index(m):
    fH = float(m.get("helmholtz_frequency_hz", np.nan))
    flow = float(m.get("mean_flow_l_s", np.nan))
    re = float(m.get("mean_reynolds", np.nan))
    mean_v = float(m.get("mean_velocity_m_s", np.nan))
    max_v = float(m.get("max_velocity_m_s", np.nan))
    sc45 = float(m.get("spectral_centroid_45_normalized", np.nan))
    H = gaussian(fH, 350, 180)
    F = gaussian(flow, 1.20, 0.65)
    T = gaussian(re, 75000, 55000)
    R = float(np.clip(mean_v / max_v, 0, 1)) if np.isfinite(mean_v) and np.isfinite(max_v) and max_v > 0 else 0.5
    S = gaussian(sc45, 9.5, 2.5)
    score = 100.0 * (0.30*H + 0.25*F + 0.20*T + 0.15*R + 0.10*S)
    return {"iqb_score": score, "iqb_H_helmholtz": H, "iqb_F_fluxo": F, "iqb_T_turbulencia": T, "iqb_R_regularidade": R, "iqb_S_espectral": S}

def compute_printability_score(m):
    throat = float(m.get("throat_area_mm2_p05", np.nan))
    volume = float(m.get("cavity_volume_est_mm3", np.nan))
    length = float(m.get("length_mm", np.nan))
    transition = float(m.get("throat_transition_mean", np.nan))
    rail = float(m.get("rail_asymmetry_mean", np.nan))
    throat_score = 0.5 if not np.isfinite(throat) else float(np.clip((throat - 2.0) / 18.0, 0, 1))
    volume_score = gaussian(volume, 22000, 18000)
    length_score = gaussian(length, 105, 30)
    transition_score = 0.5 if not np.isfinite(transition) else float(1 - np.clip(transition, 0, 1))
    rail_score = 0.5 if not np.isfinite(rail) else float(1 - np.clip(rail, 0, 1))
    ps = 100.0 * (0.25*throat_score + 0.20*volume_score + 0.15*length_score + 0.20*transition_score + 0.20*rail_score)
    return {
        "printability_score": ps,
        "printability_throat_component": throat_score,
        "printability_volume_component": volume_score,
        "printability_length_component": length_score,
        "printability_transition_component": transition_score,
        "printability_rail_component": rail_score,
    }

def compute_nmi(m, original=None):
    iqb = float(m.get("iqb_score", 50)) / 100
    blc = float(m.get("blc_score", 50)) / 100
    ps = float(m.get("printability_score", 50)) / 100
    sc = gaussian(float(m.get("spectral_centroid_45_normalized", np.nan)), 9.5, 2.2)
    re = gaussian(float(m.get("mean_reynolds", np.nan)), 75000, 50000)
    flow = gaussian(float(m.get("mean_flow_l_s", np.nan)), 1.15, 0.55)
    stability = 0.5
    if original:
        cols = ["length_mm", "throat_area_mm2_p05", "chamber_area_mm2_p95", "cavity_volume_est_mm3", "helmholtz_frequency_hz"]
        diffs = []
        for c in cols:
            a, b = float(m.get(c, np.nan)), float(original.get(c, np.nan))
            if np.isfinite(a) and np.isfinite(b) and abs(b) > 1e-9:
                diffs.append(abs(a-b)/abs(b))
        if diffs:
            stability = float(np.exp(-0.5 * (np.mean(diffs) / 0.35) ** 2))
    nmi = 100.0 * (0.25*iqb + 0.20*blc + 0.15*flow + 0.10*re + 0.10*sc + 0.10*stability + 0.10*ps)
    return {
        "nmi_score": nmi,
        "nmi_iqb_component": iqb,
        "nmi_blc_component": blc,
        "nmi_flow_component": flow,
        "nmi_reynolds_component": re,
        "nmi_spectral_component": sc,
        "nmi_geometry_stability_component": stability,
        "nmi_printability_component": ps,
    }
