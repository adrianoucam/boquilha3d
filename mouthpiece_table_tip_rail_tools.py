# -*- coding: utf-8 -*-
"""
mouthpiece_table_tip_rail_tools.py

Ferramentas para melhorar:
- MESA da boquilha: reta após o ponto de inflexão / break point;
- ABERTURA / TIP: curva elíptica baseada na planilha de facing;
- TRILHOS: simetria funcional e micro-raio controlado;
- MALHA: exportação com reparo não-voxel, preservando detalhes.

Base matemática:
Modelo elíptico/radial do MouthpieceFacingCalculator:
    y_scaled = feeler_inches * 2 / 0.03937
    t = asin((y_scaled - b) / b)
    x = offset_x - a*cos(t)

Para aplicar no STL, uso o inverso:
    cos(t) = (offset_x - glass_gauge_mm) / a
    feeler_inches = (b + b*sin(t)) / (2 / 0.03937)

E normalizo a curva para que:
    distância 0 mm da ponta  -> tip_opening_mm
    distância facing_length  -> 0 mm
    após facing_length       -> mesa reta
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import json
import math
from typing import Dict, Optional, Tuple

import numpy as np
import trimesh


# ============================================================
# Calculadora elíptica de facing
# ============================================================

class MouthpieceFacingCalculator:
    """
    Cálculo elíptico/radial baseado na planilha de facing.

    facing_length:
        posição em mm onde a abertura residual da lâmina 0.0015" ocorre.
        No STL, usamos esse ponto como break/inflexão e zeramos a curva ali
        para manter a mesa reta depois dele.

    a, b:
        semi-eixos da elipse. a=b gera curva radial.
    """
    def __init__(
        self,
        facing_length: float = 25.0,
        a: float = 200.0,
        b: float = 200.0,
        conversion_factor: float = 0.03937,
        fix_typo: bool = True,
    ):
        self.L = float(facing_length)
        self.a = float(a)
        self.b = float(b)
        self.conversion_factor = float(conversion_factor)
        self.y0_conversion = self.conversion_factor if fix_typo else 0.0397

        y0_inches = 0.0015
        y0_scaled = y0_inches * 2.0 / self.y0_conversion
        val = (y0_scaled - self.b) / self.b
        val = max(-1.0, min(1.0, val))
        self.t0 = -math.asin(val)
        self.offset_x = self.L + self.a * math.cos(self.t0)

        # abertura residual no break, usada para normalizar curva para zero no break.
        self.break_feeler_in = self.get_feeler_thickness_raw(self.L)
        self.tip_feeler_in = self.get_feeler_thickness_raw(0.0)

    def get_glass_gauge(self, feeler_thickness_inches: float) -> Optional[float]:
        if feeler_thickness_inches <= 0:
            return None
        y_scaled = feeler_thickness_inches * 2.0 / self.conversion_factor
        val = (y_scaled - self.b) / self.b
        val = max(-1.0, min(1.0, val))
        t = math.asin(val)
        return self.offset_x - self.a * math.cos(t)

    def get_feeler_thickness_raw(self, glass_gauge_reading_mm: float) -> float:
        cos_t = (self.offset_x - float(glass_gauge_reading_mm)) / self.a
        cos_t = max(-1.0, min(1.0, cos_t))
        t = -math.acos(cos_t)
        y_scaled = self.b + self.b * math.sin(t)
        return y_scaled / (2.0 / self.conversion_factor)

    def opening_mm_at_distance_from_tip(self, distance_mm: np.ndarray, tip_opening_mm: float) -> np.ndarray:
        """
        Retorna abertura desejada em mm para uma distância a partir da ponta.

        - distance <= 0: tip_opening_mm
        - distance >= L: 0
        - 0 < distance < L: curva elíptica normalizada
        """
        d = np.asarray(distance_mm, dtype=float)
        d_clip = np.clip(d, 0.0, self.L)

        raw = np.vectorize(self.get_feeler_thickness_raw)(d_clip)
        raw0 = self.tip_feeler_in
        rawL = self.break_feeler_in
        denom = max(raw0 - rawL, 1e-12)

        normalized = np.clip((raw - rawL) / denom, 0.0, 1.0)
        opening = float(tip_opening_mm) * normalized
        opening[d >= self.L] = 0.0
        opening[d <= 0.0] = float(tip_opening_mm)
        return opening

    def table(self, n: int = 51, tip_opening_mm: float = 1.10):
        xs = np.linspace(0.0, self.L, n)
        ys = self.opening_mm_at_distance_from_tip(xs, tip_opening_mm)
        return xs, ys


# ============================================================
# Geometria STL
# ============================================================

@dataclass
class FacingRailConfig:
    facing_length_mm: float = 25.0
    tip_opening_mm: float = 1.10
    ellipse_a: float = 200.0
    ellipse_b: float = 200.0

    # table_side: auto, floor ou roof.
    table_side: str = "auto"

    # table_direction:
    # -1 costuma afastar a mesa para baixo no sistema local;
    # +1 inverte caso o STL esteja orientado ao contrário.
    table_direction: float = -1.0

    # proporção da largura usada para detectar trilhos.
    rail_width_frac: float = 0.68

    # micro-raio lateral nos trilhos.
    rail_micro_radius_mm: float = 0.18

    # aplica mesa reta depois do break.
    enforce_straight_table: bool = True

    # aplica curva elíptica no facing.
    enforce_elliptic_facing: bool = True

    # aplica micro-raio/simetria nos trilhos.
    improve_rails: bool = True

    # reparo não-voxel na exportação.
    repair_on_export: bool = True
    use_meshfix: bool = True
    require_watertight: bool = False


@dataclass
class LocalFrame:
    axis: np.ndarray
    u: np.ndarray
    w: np.ndarray
    center: np.ndarray
    xnorm: np.ndarray
    s_mm: np.ndarray
    y: np.ndarray
    z: np.ndarray
    width: float
    height: float
    span: float


def safe_norm(v, eps=1e-12):
    n = np.linalg.norm(v)
    return v if n < eps else v / n


def build_basis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    tmp = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(tmp, axis)) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    u = safe_norm(np.cross(axis, tmp))
    w = safe_norm(np.cross(axis, u))
    return u, w


def estimate_axis(mesh: trimesh.Trimesh) -> np.ndarray:
    pts = mesh.vertices
    X = pts - pts.mean(axis=0)
    _, _, vh = np.linalg.svd(X, full_matrices=False)
    axis = safe_norm(vh[0])

    # orientar para ponta -> interior: a ponta tende a ter menor área.
    proj = pts @ axis
    pmin, pmax = proj.min(), proj.max()
    span = max(pmax - pmin, 1e-9)

    def approx_area(c):
        sub = pts[np.abs(proj - c) < span * 0.04]
        if len(sub) < 10:
            return np.inf
        u, w = build_basis(axis)
        q = np.c_[sub @ u, sub @ w]
        return float(np.ptp(q[:, 0]) * np.ptp(q[:, 1]) * 0.65)

    if approx_area(pmax - span * 0.04) < approx_area(pmin + span * 0.04):
        axis = -axis
    return axis


def make_frame(mesh: trimesh.Trimesh) -> LocalFrame:
    axis = estimate_axis(mesh)
    u, w = build_basis(axis)
    pts = mesh.vertices

    proj = pts @ axis
    pmin, pmax = proj.min(), proj.max()
    span = max(pmax - pmin, 1e-12)
    xnorm = (proj - pmin) / span
    s_mm = xnorm * span

    center = pts.mean(axis=0)
    y = (pts - center) @ u
    z = (pts - center) @ w

    width = float(np.percentile(np.abs(y), 95)) + 1e-9
    height = float(np.percentile(np.abs(z), 95)) + 1e-9
    return LocalFrame(axis, u, w, center, xnorm, s_mm, y, z, width, height, span)


def smoothstep(x, edge0, edge1):
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def side_mask(frame: LocalFrame) -> np.ndarray:
    return np.clip(np.abs(frame.y) / frame.width, 0.0, 1.0)


def roof_mask(frame: LocalFrame) -> np.ndarray:
    return np.clip((frame.z / frame.height + 0.1) / 1.1, 0.0, 1.0)


def floor_mask(frame: LocalFrame) -> np.ndarray:
    return roof_mask(LocalFrame(
        frame.axis, frame.u, frame.w, frame.center, frame.xnorm, frame.s_mm,
        frame.y, -frame.z, frame.width, frame.height, frame.span
    ))


def choose_table_side(frame: LocalFrame, cfg: FacingRailConfig) -> str:
    side = cfg.table_side.lower().strip()
    if side in ("floor", "roof"):
        return side

    # Heurística: a mesa costuma ser a face mais plana na região de facing/table.
    x_zone = (frame.s_mm >= cfg.facing_length_mm * 0.25) & (frame.s_mm <= cfg.facing_length_mm + 20.0)
    rail_zone = side_mask(frame) > cfg.rail_width_frac

    candidates = {}
    for name, mask_fun in [("floor", floor_mask), ("roof", roof_mask)]:
        m = x_zone & rail_zone & (mask_fun(frame) > 0.55)
        if np.sum(m) < 20:
            candidates[name] = np.inf
        else:
            candidates[name] = float(np.nanstd(frame.z[m]))
    return min(candidates, key=candidates.get)


def table_mask(frame: LocalFrame, cfg: FacingRailConfig, chosen_side: str) -> np.ndarray:
    base = floor_mask(frame) if chosen_side == "floor" else roof_mask(frame)
    # Prioriza face da mesa e trilhos; evita mexer muito no interior.
    lateral = 0.35 + 0.65 * side_mask(frame)
    return np.clip(base * lateral, 0.0, 1.0)


def clean_mesh_non_voxel(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    m = mesh.copy()
    try:
        if hasattr(m, "unique_faces"):
            m.update_faces(m.unique_faces())
        else:
            m.remove_duplicate_faces()
    except Exception:
        pass
    try:
        if hasattr(m, "nondegenerate_faces"):
            m.update_faces(m.nondegenerate_faces())
        else:
            m.remove_degenerate_faces()
    except Exception:
        pass
    try:
        m.remove_unreferenced_vertices()
    except Exception:
        pass
    try:
        m.merge_vertices()
    except Exception:
        pass
    try:
        trimesh.repair.fix_normals(m)
        trimesh.repair.fix_winding(m)
        trimesh.repair.fix_inversion(m)
        trimesh.repair.fill_holes(m)
    except Exception:
        pass
    try:
        m.process(validate=True)
    except Exception:
        pass
    return m


def meshfix_repair_non_voxel(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    try:
        import pymeshfix
        mf = pymeshfix.MeshFix(mesh.vertices, mesh.faces)
        try:
            mf.repair(verbose=False, joincomp=True, remove_smallest_components=False)
        except TypeError:
            mf.repair()
        out = trimesh.Trimesh(vertices=mf.v, faces=mf.f, process=False)
        return clean_mesh_non_voxel(out)
    except Exception:
        return clean_mesh_non_voxel(mesh)


def mesh_quality(mesh: trimesh.Trimesh) -> Dict[str, object]:
    q: Dict[str, object] = {}
    q["vertices"] = int(len(mesh.vertices))
    q["faces"] = int(len(mesh.faces))
    for attr in ["is_watertight", "is_winding_consistent", "is_volume", "is_empty"]:
        try:
            q[attr] = bool(getattr(mesh, attr))
        except Exception:
            q[attr] = None
    try:
        edges = mesh.edges_sorted
        _, counts = np.unique(edges, axis=0, return_counts=True)
        q["open_edges_count"] = int(np.sum(counts == 1))
        q["overused_edges_count_gt_2"] = int(np.sum(counts > 2))
        q["nonmanifold_edges_count"] = int(np.sum(counts != 2))
    except Exception:
        q["open_edges_count"] = None
        q["overused_edges_count_gt_2"] = None
        q["nonmanifold_edges_count"] = None
    try:
        q["euler_number"] = int(mesh.euler_number)
        q["volume"] = float(mesh.volume)
        q["area"] = float(mesh.area)
    except Exception:
        pass
    return q


# ============================================================
# Aplicação da mesa/tip/trilhos
# ============================================================

def apply_table_tip_rail_refinement(mesh: trimesh.Trimesh, cfg: FacingRailConfig) -> Tuple[trimesh.Trimesh, Dict[str, object]]:
    """
    Aplica:
    1. Mesa reta depois da distância de facing.
    2. Curva elíptica do facing da ponta até o break.
    3. Abertura de tip controlada por tip_opening_mm.
    4. Trilhos com micro-raio/simetria.

    Não usa voxel. A topologia da malha é preservada.
    """
    m = mesh.copy()
    frame = make_frame(m)
    chosen_side = choose_table_side(frame, cfg)
    tmask = table_mask(frame, cfg, chosen_side)

    calc = MouthpieceFacingCalculator(
        facing_length=cfg.facing_length_mm,
        a=cfg.ellipse_a,
        b=cfg.ellipse_b,
        fix_typo=True,
    )

    # plano de mesa: mediana no trecho reto após o break.
    straight_zone = (
        (frame.s_mm >= cfg.facing_length_mm + 2.0) &
        (frame.s_mm <= min(frame.span, cfg.facing_length_mm + 35.0)) &
        (tmask > 0.45)
    )
    if np.sum(straight_zone) < 20:
        straight_zone = (frame.s_mm >= cfg.facing_length_mm) & (tmask > 0.45)

    if np.sum(straight_zone) < 10:
        # fallback: extremo da mesa
        straight_zone = tmask > 0.65

    z_plane = float(np.median(frame.z[straight_zone])) if np.sum(straight_zone) else 0.0

    desired_open = calc.opening_mm_at_distance_from_tip(frame.s_mm, cfg.tip_opening_mm)

    # target da mesa/facing em coordenada local z.
    if cfg.enforce_elliptic_facing:
        z_target = z_plane + cfg.table_direction * desired_open
    else:
        z_target = np.full_like(frame.z, z_plane)

    # depois do facing, mesa reta.
    if cfg.enforce_straight_table:
        z_target = np.where(frame.s_mm >= cfg.facing_length_mm, z_plane, z_target)

    # blend axial: só mexe região da ponta/facing e um pouco após break para nivelar mesa.
    axial = 1.0 - smoothstep(frame.s_mm, cfg.facing_length_mm + 15.0, cfg.facing_length_mm + 35.0)
    axial = np.clip(axial, 0.0, 1.0)

    # no facing a atuação deve ser forte na mesa e trilhos.
    blend = np.clip(tmask * axial, 0.0, 1.0)

    dz = (z_target - frame.z) * blend
    m.vertices = m.vertices + frame.w[None, :] * dz[:, None]

    # Recalcula frame após ajustar mesa.
    frame2 = make_frame(m)

    if cfg.improve_rails:
        sm = side_mask(frame2)
        rail = smoothstep(sm, cfg.rail_width_frac, 0.98)
        axial_rail = 1.0 - smoothstep(frame2.s_mm, cfg.facing_length_mm + 5.0, cfg.facing_length_mm + 25.0)
        table_local = table_mask(frame2, cfg, chosen_side)

        # micro-raio lateral: desloca bordas de forma simétrica.
        radius = float(cfg.rail_micro_radius_mm)
        lateral_disp = radius * rail * axial_rail * table_local * np.sign(frame2.y)
        m.vertices = m.vertices + frame2.u[None, :] * lateral_disp[:, None]

        # leve suavização vertical nos trilhos para seguirem o mesmo perfil elíptico.
        frame3 = make_frame(m)
        desired_open3 = calc.opening_mm_at_distance_from_tip(frame3.s_mm, cfg.tip_opening_mm)
        z_target3 = z_plane + cfg.table_direction * desired_open3
        z_target3 = np.where(frame3.s_mm >= cfg.facing_length_mm, z_plane, z_target3)
        rail_blend = np.clip(rail * axial_rail * table_local, 0.0, 1.0)
        dz3 = (z_target3 - frame3.z) * rail_blend
        m.vertices = m.vertices + frame3.w[None, :] * dz3[:, None]

    # Reparo não-voxel.
    before = mesh_quality(m)
    if cfg.repair_on_export:
        m = clean_mesh_non_voxel(m)
        if cfg.use_meshfix and not m.is_watertight:
            m = meshfix_repair_non_voxel(m)
    after = mesh_quality(m)

    report = {
        "config": asdict(cfg),
        "chosen_table_side": chosen_side,
        "z_plane_local": z_plane,
        "mesh_quality_before_repair": before,
        "mesh_quality_after_repair": after,
        "facing_profile_sample_mm": [
            {"distance_from_tip_mm": float(x), "opening_mm": float(y)}
            for x, y in zip(*calc.table(n=21, tip_opening_mm=cfg.tip_opening_mm))
        ],
    }

    if cfg.require_watertight and not bool(after.get("is_watertight")):
        raise RuntimeError(
            "A malha ainda não ficou watertight com reparo não-voxel. "
            "Verifique o STL original ou use reparo externo antes da geração."
        )

    return m, report


def load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        mesh = mesh.dump(concatenate=True)
    if mesh.vertices.size == 0 or mesh.faces.size == 0:
        raise ValueError(f"STL vazio/inválido: {path}")
    return mesh


def export_refined_stl(input_stl: Path, output_stl: Path, cfg: FacingRailConfig) -> Dict[str, object]:
    mesh = load_mesh(Path(input_stl))
    refined, report = apply_table_tip_rail_refinement(mesh, cfg)
    output_stl.parent.mkdir(parents=True, exist_ok=True)
    refined.export(output_stl)

    report_path = output_stl.with_suffix(".mesh_quality.json")
    report["input_stl"] = str(input_stl)
    report["output_stl"] = str(output_stl)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
