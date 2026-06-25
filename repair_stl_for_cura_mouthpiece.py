# -*- coding: utf-8 -*-
"""
repair_stl_for_cura_mouthpiece.py

Repara e diagnostica STL para Cura, com foco em boquilhas FDM.

Instale:
    pip install trimesh numpy scipy networkx scikit-image pymeshfix

Uso:
    python repair_stl_for_cura_mouthpiece.py --input "boquilha.stl" --out_dir "reparo_boquilha"

Se ainda ficar vermelho no Cura:
    python repair_stl_for_cura_mouthpiece.py --input "boquilha.stl" --out_dir "reparo_boquilha" --voxel_sizes "0.08,0.10,0.15,0.20"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import trimesh


def load_as_trimesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        mesh = mesh.dump(concatenate=True)
    if mesh.vertices.size == 0 or mesh.faces.size == 0:
        raise ValueError("STL sem vertices/faces validos.")
    return mesh


def clean_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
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


def conservative_repair(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    m = clean_mesh(mesh)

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

    return clean_mesh(m)


def meshfix_repair(mesh: trimesh.Trimesh) -> trimesh.Trimesh | None:
    try:
        import pymeshfix
    except Exception:
        return None

    try:
        mf = pymeshfix.MeshFix(mesh.vertices, mesh.faces)
        try:
            mf.repair(verbose=False, joincomp=True, remove_smallest_components=False)
        except TypeError:
            mf.repair()
        fixed = trimesh.Trimesh(vertices=mf.v, faces=mf.f, process=False)
        return conservative_repair(fixed)
    except Exception:
        return None


def voxel_repair(mesh: trimesh.Trimesh, pitch: float) -> trimesh.Trimesh | None:
    try:
        m = conservative_repair(mesh)
        vox = m.voxelized(pitch)
        try:
            vox = vox.fill()
        except Exception:
            pass
        out = vox.marching_cubes
        return conservative_repair(out)
    except Exception:
        return None


def diagnostics(mesh: trimesh.Trimesh, label: str) -> dict:
    d = {"label": label}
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
        d["area"] = float(mesh.area)
    except Exception:
        d["area"] = None

    try:
        b = mesh.bounds
        d["bbox_dims_mm"] = [float(x) for x in (b[1] - b[0])]
    except Exception:
        d["bbox_dims_mm"] = None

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

    try:
        comps = mesh.split(only_watertight=False)
        d["components"] = int(len(comps))
        d["component_faces_top10"] = [int(len(c.faces)) for c in comps[:10]]
    except Exception:
        d["components"] = None

    return d


def write_report(path: Path, report: list[dict], notes: list[str]) -> None:
    lines = []
    lines.append("RELATORIO DE REPARO STL PARA CURA")
    lines.append("=" * 50)
    lines.append("")
    lines.append("Observacao: no Cura, vermelho pode significar mesh aberta, normais invertidas,")
    lines.append("overhang/suporte necessario, parede fina, intersecoes ou cascas sobrepostas.")
    lines.append("")
    if notes:
        lines.append("Notas:")
        for n in notes:
            lines.append(f"- {n}")
        lines.append("")

    for d in report:
        lines.append(f"## {d.get('label')}")
        for k, v in d.items():
            if k != "label":
                lines.append(f"{k}: {v}")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def parse_voxel_sizes(text: str) -> list[float]:
    vals = []
    for x in str(text).split(","):
        x = x.strip()
        if x:
            vals.append(float(x))
    return vals or [0.10, 0.15]


def export_mesh(mesh: trimesh.Trimesh | None, path: Path) -> bool:
    if mesh is None:
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(path)
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out_dir", default="stl_repair_output")
    ap.add_argument("--voxel_sizes", default="0.10,0.15")
    ap.add_argument("--keep_largest_component", action="store_true")
    args = ap.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = input_path.stem

    mesh = load_as_trimesh(input_path)
    notes = []
    report = [diagnostics(mesh, "original")]

    if args.keep_largest_component:
        try:
            comps = mesh.split(only_watertight=False)
            if comps:
                mesh = max(comps, key=lambda c: len(c.faces))
                notes.append("Mantido apenas o maior componente da malha.")
        except Exception:
            notes.append("Falha ao separar componentes.")

    tri = conservative_repair(mesh)
    report.append(diagnostics(tri, "trimesh_conservative"))
    export_mesh(tri, out_dir / f"{base}_trimesh_repaired.stl")

    mf = meshfix_repair(mesh)
    if mf is not None:
        report.append(diagnostics(mf, "pymeshfix"))
        export_mesh(mf, out_dir / f"{base}_meshfix_repaired.stl")
    else:
        notes.append("PyMeshFix nao instalado ou falhou.")

    for pitch in parse_voxel_sizes(args.voxel_sizes):
        vx = voxel_repair(mesh, pitch)
        label = f"voxel_pitch_{pitch:.3f}mm"
        if vx is not None:
            report.append(diagnostics(vx, label))
            export_mesh(vx, out_dir / f"{base}_voxel_{str(pitch).replace('.', 'p')}mm.stl")
        else:
            notes.append(f"Voxel repair falhou para pitch={pitch} mm.")

    txt = out_dir / f"{base}_diagnostic_report.txt"
    js = out_dir / f"{base}_diagnostic_report.json"
    write_report(txt, report, notes)
    js.write_text(json.dumps({"diagnostics": report, "notes": notes}, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n===== REPARO FINALIZADO =====")
    print("Entrada:", input_path)
    print("Saida:", out_dir)
    print("\nArquivos gerados:")
    for p in sorted(out_dir.glob(f"{base}*")):
        print("-", p.name)

    print("\nOrdem de teste no Cura:")
    print("1) *_trimesh_repaired.stl")
    print("2) *_meshfix_repaired.stl")
    print("3) *_voxel_0p10mm.stl")
    print("4) *_voxel_0p15mm.stl")


if __name__ == "__main__":
    main()
