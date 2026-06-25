# -*- coding: utf-8 -*-
from __future__ import annotations
from pathlib import Path
import hashlib
from typing import Tuple, Dict
import numpy as np
import pandas as pd
import trimesh

C_SOUND = 343.0

def stable_id(text: str) -> str:
    return hashlib.md5(str(text).encode("utf-8")).hexdigest()[:12]

def safe_norm(v, eps=1e-12):
    n = np.linalg.norm(v)
    return v if n < eps else v / n

def normalize_field(x):
    x = np.nan_to_num(np.asarray(x, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    mn, mx = float(np.min(x)), float(np.max(x))
    return np.zeros_like(x) if mx - mn < 1e-12 else (x - mn) / (mx - mn)

def smooth_1d(y, window=7):
    y = np.asarray(y, dtype=float)
    if len(y) < 3:
        return y
    window = max(3, int(window))
    if window % 2 == 0:
        window += 1
    pad = window // 2
    return np.convolve(np.pad(y, pad, mode="edge"), np.ones(window) / window, mode="valid")

def safe_gradient(y, x):
    try:
        return np.gradient(y, x)
    except Exception:
        return np.gradient(y)

def load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        mesh = mesh.dump(concatenate=True)
    mesh.remove_unreferenced_vertices()
    if mesh.vertices.shape[0] == 0:
        raise ValueError(f"STL sem vértices: {path}")
    return mesh

def build_basis(axis):
    tmp = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(tmp, axis)) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    u = safe_norm(np.cross(axis, tmp))
    w = safe_norm(np.cross(axis, u))
    return u, w

def approximate_area_at(points, axis, position, thickness):
    proj = points @ axis
    sub = points[np.abs(proj - position) < thickness]
    if len(sub) < 10:
        return np.inf
    u, w = build_basis(axis)
    pts2 = np.column_stack([sub @ u, sub @ w])
    return float((pts2[:, 0].max() - pts2[:, 0].min()) * (pts2[:, 1].max() - pts2[:, 1].min()) * 0.65)

def estimate_axis(mesh):
    points = mesh.vertices
    X = points - points.mean(axis=0)
    _, _, vh = np.linalg.svd(X, full_matrices=False)
    axis = safe_norm(vh[0])
    proj = points @ axis
    pmin, pmax = proj.min(), proj.max()
    span = pmax - pmin
    th = max(span * 0.04, 1e-6)
    if approximate_area_at(points, axis, pmax - th, th) < approximate_area_at(points, axis, pmin + th, th):
        axis = -axis
    return axis

def estimate_sections(mesh, axis, n_sections=180):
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
        raise ValueError("Poucas seções válidas extraídas do STL.")
    return df

def helmholtz_frequency(area_m2, volume_m3, neck_length_m):
    if area_m2 <= 0 or volume_m3 <= 0 or neck_length_m <= 0:
        return float("nan")
    return float((C_SOUND / (2.0 * np.pi)) * np.sqrt(area_m2 / (volume_m3 * neck_length_m)))

def geometry_and_blc_from_sections(sections):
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
    bl_loss = normalize_field(0.55 * area_change + 0.45 * normalize_field(1.0 / np.maximum(area_smooth, 1e-6)))
    w_norm = sec["width_mm"].to_numpy() / max(np.median(sec["width_mm"]), 1e-9)
    h_norm = sec["height_mm"].to_numpy() / max(np.median(sec["height_mm"]), 1e-9)
    rail_asym = normalize_field(np.abs(w_norm - smooth_1d(w_norm, 9)) + 0.6 * np.abs(h_norm - smooth_1d(h_norm, 9)))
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
    return metrics

def add_mesh_bbox_metrics(mesh, sections, metrics):
    bounds = mesh.bounds
    dims = np.asarray(bounds[1] - bounds[0], dtype=float)
    s = np.sort(dims)
    metrics.update({
        "bbox_x_mm": float(dims[0]),
        "bbox_y_mm": float(dims[1]),
        "bbox_z_mm": float(dims[2]),
        "bbox_min_dim_mm": float(s[0]),
        "bbox_mid_dim_mm": float(s[1]),
        "bbox_max_dim_mm": float(s[2]),
        "width_height_ratio": float(sections["width_mm"].median() / max(sections["height_mm"].median(), 1e-9)),
    })
    return metrics

def extract_signature(sections, n=180):
    sec = sections.sort_values("x_normalized_tip_to_inside")
    x = sec["x_normalized_tip_to_inside"].to_numpy()
    grid = np.linspace(0, 1, n)
    sig = np.column_stack([
        grid,
        np.interp(grid, x, sec["area_mm2"]),
        np.interp(grid, x, sec["width_mm"]),
        np.interp(grid, x, sec["height_mm"]),
    ])
    # normaliza colunas de medidas para comparação entre famílias
    sig[:, 1:] = sig[:, 1:] / np.maximum(np.nanmax(sig[:, 1:], axis=0), 1e-9)
    return sig

def analyse_stl_geometry(stl_path, n_sections=180):
    mesh = load_mesh(Path(stl_path))
    axis = estimate_axis(mesh)
    sections = estimate_sections(mesh, axis, n_sections)
    metrics = geometry_and_blc_from_sections(sections)
    metrics = add_mesh_bbox_metrics(mesh, sections, metrics)
    signature = extract_signature(sections, n_sections)
    return mesh, sections, metrics, signature
