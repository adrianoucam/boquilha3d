# -*- coding: utf-8 -*-
"""
mouthpiece_mesh_facing_tools.py

Ferramentas compartilhadas para a plataforma de Luteria Computacional:
1) reparo não-voxel de malha STL antes de exportar;
2) proteção da MESA para não deformar a região plana após o ponto de inflexão;
3) curva de facing elíptica: da ponta até o facing break; mesa reta após o break.

Não usa voxelização por padrão, para não suavizar a boquilha.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import trimesh

# Configuração global simples para compatibilidade com os geradores existentes.
FACING_LENGTH_MM = 25.0
BASE_TIP_OPENING_MM = 1.10
ENFORCE_ELLIPTICAL_FACING = True
PROTECT_TABLE = True
REPAIR_ON_EXPORT = True
USE_MESHFIX = True
WRITE_REPAIR_REPORTS = True


def configure_facing(
    facing_length_mm: float = 25.0,
    tip_opening_mm: float = 1.10,
    enforce: bool = True,
    protect_table: bool = True,
    repair_on_export: bool = True,
    use_meshfix: bool = True,
    write_reports: bool = True,
):
    global FACING_LENGTH_MM, BASE_TIP_OPENING_MM, ENFORCE_ELLIPTICAL_FACING, PROTECT_TABLE
    global REPAIR_ON_EXPORT, USE_MESHFIX, WRITE_REPAIR_REPORTS
    FACING_LENGTH_MM = float(facing_length_mm)
    BASE_TIP_OPENING_MM = float(tip_opening_mm)
    ENFORCE_ELLIPTICAL_FACING = bool(enforce)
    PROTECT_TABLE = bool(protect_table)
    REPAIR_ON_EXPORT = bool(repair_on_export)
    USE_MESHFIX = bool(use_meshfix)
    WRITE_REPAIR_REPORTS = bool(write_reports)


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
    return m


def repair_mesh_non_voxel(mesh: trimesh.Trimesh, use_meshfix: bool | None = None) -> trimesh.Trimesh:
    """Reparo conservador, sem voxel/marching-cubes."""
    if use_meshfix is None:
        use_meshfix = USE_MESHFIX
    m = clean_mesh_non_voxel(mesh)
    for fn in [
        trimesh.repair.fix_normals,
        trimesh.repair.fix_winding,
        trimesh.repair.fix_inversion,
        trimesh.repair.fill_holes,
    ]:
        try:
            fn(m)
        except Exception:
            pass
    try:
        m.process(validate=True)
    except Exception:
        pass
    m = clean_mesh_non_voxel(m)

    if (not getattr(m, "is_watertight", False)) and use_meshfix:
        try:
            import pymeshfix
            mf = pymeshfix.MeshFix(m.vertices, m.faces)
            try:
                mf.repair(verbose=False, joincomp=True, remove_smallest_components=False)
            except TypeError:
                mf.repair()
            m2 = trimesh.Trimesh(vertices=mf.v, faces=mf.f, process=False)
            m2 = clean_mesh_non_voxel(m2)
            for fn in [trimesh.repair.fix_normals, trimesh.repair.fix_winding, trimesh.repair.fix_inversion, trimesh.repair.fill_holes]:
                try:
                    fn(m2)
                except Exception:
                    pass
            try:
                m2.process(validate=True)
            except Exception:
                pass
            m = clean_mesh_non_voxel(m2)
        except Exception:
            pass
    return m


def mesh_quality_report(mesh: trimesh.Trimesh) -> dict:
    d = {}
    d["vertices"] = int(len(mesh.vertices))
    d["faces"] = int(len(mesh.faces))
    for attr in ["is_watertight", "is_winding_consistent", "is_volume", "is_empty"]:
        try:
            d[attr] = bool(getattr(mesh, attr))
        except Exception:
            d[attr] = None
    try:
        d["euler_number"] = int(mesh.euler_number)
    except Exception:
        d["euler_number"] = None
    try:
        d["volume"] = float(mesh.volume)
    except Exception:
        d["volume"] = None
    try:
        edges = mesh.edges_sorted
        _, counts = np.unique(edges, axis=0, return_counts=True)
        d["open_edges_count"] = int(np.sum(counts == 1))
        d["overused_edges_count_gt_2"] = int(np.sum(counts > 2))
        d["nonmanifold_edges_count"] = int(np.sum(counts != 2))
    except Exception:
        d["open_edges_count"] = None
        d["overused_edges_count_gt_2"] = None
        d["nonmanifold_edges_count"] = None
    return d


def export_mesh_closed(mesh: trimesh.Trimesh, path: str | Path, repair: bool | None = None, write_report: bool | None = None) -> dict:
    """Exporta STL após limpeza/reparo não-voxel e grava relatório JSON lateral."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if repair is None:
        repair = REPAIR_ON_EXPORT
    if write_report is None:
        write_report = WRITE_REPAIR_REPORTS
    before = mesh_quality_report(clean_mesh_non_voxel(mesh))
    out = repair_mesh_non_voxel(mesh) if repair else clean_mesh_non_voxel(mesh)
    after = mesh_quality_report(out)
    out.export(path)
    report = {"stl": str(path), "before": before, "after": after, "repair_method": "non_voxel_trimesh_pymeshfix_optional"}
    if write_report:
        try:
            Path(str(path) + ".mesh_quality.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    return report


def facing_curve_elliptical_mm(x_from_tip_mm, facing_length_mm=None, tip_opening_mm=None):
    """
    Curva de facing elíptica/tangente à mesa.

    x_from_tip_mm = 0 na ponta; x = facing_length_mm no ponto de inflexão/facing break.
    y = tip_opening_mm na ponta; y = 0 e tangente à mesa no facing break.
    Para x >= facing_length_mm, y = 0: mesa reta.
    """
    L = FACING_LENGTH_MM if facing_length_mm is None else float(facing_length_mm)
    T = BASE_TIP_OPENING_MM if tip_opening_mm is None else float(tip_opening_mm)
    x = np.asarray(x_from_tip_mm, dtype=float)
    u = np.clip(x / max(L, 1e-9), 0.0, 1.0)
    y = T * (1.0 - np.sqrt(np.maximum(0.0, 1.0 - (1.0 - u) ** 2)))
    y = np.where(x <= L, y, 0.0)
    return y


def elliptical_facing_delta(frame, percent: float, mode: str = "tip", invert_roof: bool = False):
    """
    Delta de deslocamento para operações de facing, respeitando mesa reta após o facing break.
    mode:
      - tip_open: aumenta tip opening mantendo comprimento de facing;
      - tip_close: reduz tip opening;
      - longer: aumenta comprimento de facing mantendo tip opening;
      - shorter: reduz comprimento de facing;
      - raise/lower: ajuste fino da curva dentro do intervalo do facing.
    """
    L0 = float(FACING_LENGTH_MM)
    T0 = float(BASE_TIP_OPENING_MM)
    p = float(percent) / 100.0
    x_mm = frame.xnorm * frame.span

    if mode == "tip_open":
        L1, T1 = L0, T0 * (1.0 + p)
    elif mode == "tip_close":
        L1, T1 = L0, max(0.05, T0 * (1.0 - p))
    elif mode == "longer":
        L1, T1 = L0 * (1.0 + p), T0
    elif mode == "shorter":
        L1, T1 = max(4.0, L0 * (1.0 - p)), T0
    elif mode == "raise":
        L1, T1 = L0, T0
    elif mode == "lower":
        L1, T1 = L0, T0
    else:
        L1, T1 = L0, T0

    base = facing_curve_elliptical_mm(x_mm, L0, T0)
    target = facing_curve_elliptical_mm(x_mm, L1, T1)
    delta_mm = target - base
    if mode == "raise":
        delta_mm += (p * T0) * (facing_curve_elliptical_mm(x_mm, L0, 1.0))
    elif mode == "lower":
        delta_mm -= (p * T0) * (facing_curve_elliptical_mm(x_mm, L0, 1.0))

    # Só age até o maior dos comprimentos de facing; após isso é mesa reta.
    active = (x_mm <= max(L0, L1)).astype(float)
    z = -frame.z if invert_roof else frame.z
    roof_mask = np.clip((z / frame.height + 0.1) / 1.1, 0.0, 1.0)
    side_mask = np.clip(np.abs(frame.y) / max(frame.width, 1e-9), 0.0, 1.0)
    width_weight = 0.85 + 0.15 * (1.0 - side_mask)
    return frame.w[None, :] * (delta_mm * active * roof_mask * width_weight)[:, None]


def apply_table_protection(base_mesh: trimesh.Trimesh, modified_mesh: trimesh.Trimesh, frame, invert_roof: bool = False, facing_length_mm: float | None = None) -> trimesh.Trimesh:
    """Zera deslocamentos na mesa reta após o ponto de inflexão/facing break."""
    if not PROTECT_TABLE:
        return modified_mesh
    L = FACING_LENGTH_MM if facing_length_mm is None else float(facing_length_mm)
    x_mm = frame.xnorm * frame.span
    z = -frame.z if invert_roof else frame.z
    roof_mask = np.clip((z / frame.height + 0.1) / 1.1, 0.0, 1.0)
    side_mask = np.clip(np.abs(frame.y) / max(frame.width, 1e-9), 0.0, 1.0)
    protect = (x_mm >= L) & (roof_mask > 0.55) & (side_mask < 0.98)
    m = modified_mesh.copy()
    if len(m.vertices) == len(base_mesh.vertices):
        m.vertices[protect] = base_mesh.vertices[protect]
    return m
