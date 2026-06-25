# -*- coding: utf-8 -*-
"""
generate_mouthpiece_generation2_learning_fixed.py
Correção da Geração 2 orientada por aprendizado.

Corrige:
- NameError: export_mesh não definido;
- KeyError: seed_stl quando todas as seeds falham;
- warnings/depreciações do trimesh quando possível.

Uso: substitua o antigo generate_mouthpiece_generation2_learning.py por este arquivo
ou rode diretamente ajustando o pipeline para chamar este nome.
"""
from __future__ import annotations
import argparse, json, re, shutil
from pathlib import Path
from itertools import combinations
from dataclasses import dataclass
import numpy as np
import pandas as pd
import trimesh

from mouthpiece_mesh_facing_tools import (
    configure_facing, export_mesh_closed, repair_mesh_non_voxel,
    apply_table_protection, mesh_quality_report
)


def safe_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", Path(str(text)).stem).strip("_") or "mouthpiece"


def safe_norm(v, eps=1e-12):
    n = np.linalg.norm(v)
    return v if n < eps else v / n


def clean_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    try:
        if hasattr(mesh, "unique_faces"):
            mesh.update_faces(mesh.unique_faces())
        elif hasattr(mesh, "remove_duplicate_faces"):
            mesh.remove_duplicate_faces()
    except Exception:
        pass
    try:
        if hasattr(mesh, "nondegenerate_faces"):
            mesh.update_faces(mesh.nondegenerate_faces())
        elif hasattr(mesh, "remove_degenerate_faces"):
            mesh.remove_degenerate_faces()
    except Exception:
        pass
    try:
        mesh.remove_unreferenced_vertices()
    except Exception:
        pass
    return mesh


def load_mesh(path: str):
    mesh = trimesh.load_mesh(path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        mesh = mesh.dump(concatenate=True)
    mesh = repair_mesh_non_voxel(mesh)
    if mesh.vertices.shape[0] == 0:
        raise ValueError(f"STL sem vértices válidos: {path}")
    return mesh


def export_mesh(mesh: trimesh.Trimesh, path: Path):
    # Exporta sempre com reparo não-voxel e relatório de qualidade ao lado do STL.
    return export_mesh_closed(mesh, path)


def build_basis(axis):
    tmp = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(tmp, axis)) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    u = safe_norm(np.cross(axis, tmp))
    w = safe_norm(np.cross(axis, u))
    return u, w


def estimate_axis(mesh):
    X = mesh.vertices - mesh.vertices.mean(axis=0)
    _, _, vh = np.linalg.svd(X, full_matrices=False)
    axis = safe_norm(vh[0])
    p = mesh.vertices @ axis
    pmin, pmax = p.min(), p.max()
    span = max(pmax - pmin, 1e-9)

    def area_at(c):
        pts = mesh.vertices[np.abs(p - c) < span * 0.04]
        if len(pts) < 10:
            return np.inf
        u, w = build_basis(axis)
        q = np.c_[pts @ u, pts @ w]
        return float(np.ptp(q[:, 0]) * np.ptp(q[:, 1]) * 0.65)

    if area_at(pmax - span * 0.04) < area_at(pmin + span * 0.04):
        axis = -axis
    return axis


@dataclass
class Frame:
    axis: np.ndarray
    u: np.ndarray
    w: np.ndarray
    center: np.ndarray
    xnorm: np.ndarray
    y: np.ndarray
    z: np.ndarray
    radial: np.ndarray
    width: float
    height: float
    span: float


def make_frame(mesh):
    axis = estimate_axis(mesh)
    u, w = build_basis(axis)
    pts = mesh.vertices
    proj = pts @ axis
    pmin, pmax = proj.min(), proj.max()
    span = max(pmax - pmin, 1e-12)
    xnorm = (proj - pmin) / span
    center = pts.mean(axis=0)
    y = (pts - center) @ u
    z = (pts - center) @ w
    radial = pts - center
    rn = np.linalg.norm(radial, axis=1)
    out = np.zeros_like(radial)
    mask = rn > 1e-12
    out[mask] = radial[mask] / rn[mask, None]
    return Frame(axis, u, w, center, xnorm, y, z, out,
                 float(np.percentile(np.abs(y), 95)) + 1e-9,
                 float(np.percentile(np.abs(z), 95)) + 1e-9,
                 span)


def win(x, a, b, s=0.08):
    return 1/(1+np.exp(-(x-a)/s)) * 1/(1+np.exp((x-b)/s))


def roof(f, inv=False):
    z = -f.z if inv else f.z
    return np.clip((z / f.height + 0.1) / 1.1, 0, 1)


def floor(f, inv=False):
    return roof(f, not inv)


def side(f):
    return np.clip(np.abs(f.y) / f.width, 0, 1)


def disp(mesh, d):
    m = mesh.copy()
    m.vertices = m.vertices + d
    return m


# ======================== Operações Geração 2 ========================

def rollover_baffle_refined(m, f, p, inv=False):
    a = p/100*f.height; x = f.xnorm
    c = (1.15*np.exp(-0.5*((x-.16)/.10)**2) - .25*np.exp(-0.5*((x-.42)/.18)**2)) * win(x,.02,.55)
    return disp(m, f.w[None,:]*(a*c*roof(f,inv))[:,None])


def step_baffle_refined(m, f, p, inv=False):
    a = p/100*f.height; x = f.xnorm
    c = win(x,.04,.22,.018) + .65*np.exp(-0.5*((x-.30)/.11)**2)
    return disp(m, f.w[None,:]*(a*c*roof(f,inv))[:,None])


def wedge_baffle(m, f, p, inv=False):
    a = p/100*f.height; x = f.xnorm
    c = np.clip((.42-x)/.42,0,1)**.7 * win(x,.02,.44)
    return disp(m, f.w[None,:]*(a*c*roof(f,inv))[:,None])


def inverse_wedge_baffle(m, f, p, inv=False):
    a = p/100*f.height; x = f.xnorm
    c = np.clip((x-.05)/.46,0,1)**.8 * win(x,.05,.55)
    return disp(m, -f.w[None,:]*(a*c*roof(f,inv))[:,None])


def elliptical_throat(m, f, p, inv=False):
    a = p/100*min(f.width,f.height); x = f.xnorm
    g = np.exp(-0.5*((x-.73)/.10)**2)
    lateral = f.u[None,:]*(a*g*side(f)*np.sign(f.y))[:,None]
    vertical = -f.w[None,:]*(.35*a*g*(roof(f,inv)-floor(f,inv)))[:,None]
    return disp(m, lateral + vertical)


def hyperbolic_throat(m, f, p, inv=False):
    a = p/100*min(f.width,f.height); x = f.xnorm
    prof = -.70*np.exp(-0.5*((x-.70)/.075)**2) + .45*np.exp(-0.5*((x-.58)/.12)**2) + .65*np.exp(-0.5*((x-.88)/.14)**2)
    return disp(m, f.radial*(a*prof)[:,None])


def hybrid_oval_horseshoe_chamber(m, f, p, inv=False):
    a = p/100*f.width; x = f.xnorm; w0 = win(x,.28,.82)
    side_exp = f.u[None,:]*(a*w0*(.55+.45*side(f))*side(f)*np.sign(f.y))[:,None]
    roof_relief = f.w[None,:]*(.18*a*w0*roof(f,inv))[:,None]
    floor_relief = -f.w[None,:]*(.10*a*w0*floor(f,inv))[:,None]
    return disp(m, side_exp + roof_relief + floor_relief)


def blc_chamber_texture(m, f, p, inv=False):
    a = p/100*min(f.width,f.height)*.12
    x = f.xnorm
    longitudinal = np.sin(10*np.pi*(f.y/f.width))
    axial_mod = .55 + .45*np.sin(2*np.pi*x)
    return disp(m, f.radial*(a*win(x,.30,.86)*roof(f,inv)*longitudinal*axial_mod)[:,None])


def blc_rail_micro_radius(m, f, p, inv=False):
    a = p/100*f.width*.25; x = f.xnorm
    return disp(m, f.u[None,:]*(a*win(x,.02,.54)*(side(f)**2.5)*np.sign(f.y))[:,None])


def parabolic_rollover_combo(m, f, p, inv=False):
    a = p/100*f.height
    x = np.clip((f.xnorm-.03)/.46,0,1)
    parab = 4*x*(1-x)*win(f.xnorm,.03,.50)
    rollover = .70*np.exp(-0.5*((f.xnorm-.17)/.12)**2)
    c = .65*parab + .35*rollover
    return disp(m, f.w[None,:]*(a*c*roof(f,inv))[:,None])


def oval_venturi_refined(m, f, p, inv=False):
    a = p/100*min(f.width,f.height); x = f.xnorm
    chamber_win = win(x,.30,.80)
    lateral = f.u[None,:]*(.75*a*chamber_win*side(f)*np.sign(f.y))[:,None]
    prof = .35*np.exp(-0.5*((x-.58)/.10)**2) - .55*np.exp(-0.5*((x-.72)/.08)**2) + .45*np.exp(-0.5*((x-.87)/.11)**2)
    return disp(m, lateral + f.radial*(a*prof)[:,None])


OPERATIONS = {
    "rollover_baffle_refined": rollover_baffle_refined,
    "step_baffle_refined": step_baffle_refined,
    "wedge_baffle": wedge_baffle,
    "inverse_wedge_baffle": inverse_wedge_baffle,
    "elliptical_throat": elliptical_throat,
    "hyperbolic_throat": hyperbolic_throat,
    "hybrid_oval_horseshoe_chamber": hybrid_oval_horseshoe_chamber,
    "blc_chamber_texture": blc_chamber_texture,
    "blc_rail_micro_radius": blc_rail_micro_radius,
    "parabolic_rollover_combo": parabolic_rollover_combo,
    "oval_venturi_refined": oval_venturi_refined,
}

GROUP = {
    "rollover_baffle_refined": "baffle", "step_baffle_refined": "baffle",
    "wedge_baffle": "baffle", "inverse_wedge_baffle": "baffle",
    "elliptical_throat": "throat", "hyperbolic_throat": "throat",
    "hybrid_oval_horseshoe_chamber": "chamber_type",
    "blc_chamber_texture": "surface_texture", "blc_rail_micro_radius": "rails",
    "parabolic_rollover_combo": "baffle", "oval_venturi_refined": "combined_winner_refine",
}

NOTES = {
    "rollover_baffle_refined": "rollover refinado; ataque limpo e brilho controlado",
    "step_baffle_refined": "step suavizado; projeção e ataque rápido",
    "wedge_baffle": "rampa wedge; brilho, altíssimo e projeção",
    "inverse_wedge_baffle": "wedge inverso; escurece e arredonda",
    "elliptical_throat": "throat elíptica; foco e estabilidade",
    "hyperbolic_throat": "throat hiperbólica; menor separação de fluxo",
    "hybrid_oval_horseshoe_chamber": "câmara híbrida oval + horseshoe; corpo e projeção",
    "blc_chamber_texture": "textura BLC direcional na câmara",
    "blc_rail_micro_radius": "micro-raio BLC nos trilhos",
    "parabolic_rollover_combo": "baffle parabólico + rollover",
    "oval_venturi_refined": "refino do campeão: oval + venturi",
}


def parse_percents(text):
    vals = [float(x.strip()) for x in str(text).split(",") if x.strip()]
    vals = vals or [8, 10, 12]
    bad = [v for v in vals if v < 1 or v > 50]
    if bad: raise ValueError(f"Percentuais fora de 1-50: {bad}")
    return sorted(set(vals))


def choose_score_column(df):
    for col in ["acoustic_musical_score", "musician_perception_score", "nmi_score", "iqb_score"]:
        if col in df.columns: return col
    raise ValueError("Não encontrei coluna de score.")


def select_seeds(df, top_k, per_instrument=True):
    score_col = choose_score_column(df)
    df = df.copy()
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")
    df = df.dropna(subset=[score_col])
    if per_instrument and "instrument" in df.columns:
        out = df.sort_values(score_col, ascending=False).groupby("instrument", dropna=False).head(top_k)
    else:
        out = df.sort_values(score_col, ascending=False).head(top_k)
    out["_score_col"] = score_col
    return out.reset_index(drop=True)


def operation_learning_summary(df):
    score_col = choose_score_column(df)
    rows = []
    for col in ["operation_1", "operation_2"]:
        if col in df.columns:
            g = df.dropna(subset=[col])
            g = g[g[col].astype(str).str.len() > 0]
            if len(g):
                rows.append(g.groupby(col)[score_col].agg(["mean", "max", "count"]).reset_index().rename(columns={col:"operation"}))
    best_ops = []
    if rows:
        opdf = pd.concat(rows).groupby("operation", as_index=False).agg({"mean":"mean", "max":"max", "count":"sum"}).sort_values("mean", ascending=False)
        best_ops = opdf.head(10).to_dict(orient="records")
    return {"score_column": score_col, "best_previous_operations": best_ops}


def selected_operations(args):
    if args.operations.lower() == "all": return list(OPERATIONS)
    ops = [x.strip() for x in args.operations.split(",") if x.strip()]
    bad = [x for x in ops if x not in OPERATIONS]
    if bad: raise ValueError(f"Operações inválidas: {bad}. Válidas: {list(OPERATIONS)}")
    return ops


def apply_sequence(base, ops, pct_values, invert_roof):
    m = base.copy()
    for op, pct in zip(ops, pct_values):
        fr = make_frame(m)
        changed = OPERATIONS[op](m, fr, pct, invert_roof)
        # Mantém a mesa reta após a distância de facing.
        m = apply_table_protection(m, changed, fr, invert_roof=invert_roof)
    return m


def resolve_stl_path(row):
    for col in ["stl_file", "variant_stl", "stl_path", "source_stl"]:
        if col in row and pd.notna(row[col]):
            p = Path(str(row[col]))
            if p.exists(): return p
    raise FileNotFoundError("Não consegui localizar STL da semente.")


def generate_from_seed(row, out_dir, ops, percents, args):
    src = resolve_stl_path(row)
    seed_id = safe_slug(str(row.get("stl_name", src.name)))
    instrument = str(row.get("instrument", "unknown"))
    score_col = str(row.get("_score_col", "score"))
    seed_score = row.get(score_col, row.get("acoustic_musical_score", row.get("nmi_score", np.nan)))

    seed_dir = out_dir / "seeds" / seed_id
    var_dir = out_dir / "variants" / seed_id
    seed_dir.mkdir(parents=True, exist_ok=True)
    var_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, seed_dir / src.name)
    base = load_mesh(str(src))
    rows = []

    for op in ops:
        for pct in percents:
            name = f"{seed_id}__gen2__{op}__{pct:.1f}pct.stl".replace(".", "p")
            if not name.endswith(".stl"): name += ".stl"
            dst = var_dir / name
            export_mesh(apply_sequence(base, [op], [pct], args.invert_roof), dst)
            rows.append({"generation":2, "seed_id":seed_id, "seed_stl":str(src), "seed_score":seed_score,
                         "instrument":instrument, "variant_stl":str(dst), "operation_1":op,
                         "operation_group_1":GROUP.get(op,""), "percent_1":pct, "operation_2":"",
                         "operation_group_2":"", "percent_2":"", "combination_type":"single", "notes":NOTES.get(op,"")})

    if args.combine_pairs:
        if args.smart_pairs:
            pairs = [("oval_venturi_refined","blc_rail_micro_radius"), ("oval_venturi_refined","parabolic_rollover_combo"),
                     ("hybrid_oval_horseshoe_chamber","hyperbolic_throat"), ("rollover_baffle_refined","elliptical_throat"),
                     ("wedge_baffle","hyperbolic_throat"), ("step_baffle_refined","blc_chamber_texture"),
                     ("parabolic_rollover_combo","blc_chamber_texture")]
            pairs = [(a,b) for a,b in pairs if a in ops and b in ops]
        else:
            pairs = list(combinations(ops, 2))
        for a,b in pairs:
            for pct in percents:
                name = f"{seed_id}__gen2__{a}+{b}__{pct:.1f}pct.stl".replace(".", "p")
                if not name.endswith(".stl"): name += ".stl"
                dst = var_dir / name
                export_mesh(apply_sequence(base, [a,b], [pct,pct], args.invert_roof), dst)
                rows.append({"generation":2, "seed_id":seed_id, "seed_stl":str(src), "seed_score":seed_score,
                             "instrument":instrument, "variant_stl":str(dst), "operation_1":a,
                             "operation_group_1":GROUP.get(a,""), "percent_1":pct, "operation_2":b,
                             "operation_group_2":GROUP.get(b,""), "percent_2":pct, "combination_type":"pair",
                             "notes":f"{NOTES.get(a,'')} + {NOTES.get(b,'')}"})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluations", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--top_k_seeds", type=int, default=5)
    ap.add_argument("--per_instrument", action="store_true")
    ap.add_argument("--percents", default="6,8,10,12,15")
    ap.add_argument("--operations", default="all")
    ap.add_argument("--combine_pairs", action="store_true")
    ap.add_argument("--smart_pairs", action="store_true")
    ap.add_argument("--invert_roof", action="store_true")
    ap.add_argument("--facing_length", type=float, default=25.0, help="Distância da ponta ao ponto de inflexão/facing break em mm.")
    ap.add_argument("--base_tip_opening", type=float, default=1.10, help="Abertura base na ponta em mm usada na curva elíptica.")
    ap.add_argument("--no_table_protection", action="store_true", help="Desativa proteção da mesa reta após o facing break.")
    ap.add_argument("--no_repair_on_export", action="store_true", help="Exporta sem reparo não-voxel.")
    ap.add_argument("--no_meshfix", action="store_true", help="Não tenta PyMeshFix no reparo não-voxel.")
    ap.add_argument("--no_repair_reports", action="store_true", help="Não grava *.mesh_quality.json.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_facing(
        facing_length_mm=args.facing_length,
        tip_opening_mm=args.base_tip_opening,
        protect_table=not args.no_table_protection,
        repair_on_export=not args.no_repair_on_export,
        use_meshfix=not args.no_meshfix,
        write_reports=not args.no_repair_reports,
    )
    df = pd.read_csv(args.evaluations)
    plan = operation_learning_summary(df)
    seeds = select_seeds(df, args.top_k_seeds, per_instrument=args.per_instrument)
    ops = selected_operations(args)
    pct_values = parse_percents(args.percents)

    all_rows, failures = [], []
    for _, row in seeds.iterrows():
        print(f"[SEED] {row.get('stl_name', row.get('variant_stl',''))}")
        try:
            all_rows.extend(generate_from_seed(row, out_dir, ops, pct_values, args))
        except Exception as e:
            failures.append({"seed": str(row.get("stl_name", row.get("variant_stl", "unknown"))), "error": str(e)})
            print("[ERRO SEED]", e)

    columns = ["generation", "seed_id", "seed_stl", "seed_score", "instrument", "variant_stl", "operation_1",
               "operation_group_1", "percent_1", "operation_2", "operation_group_2", "percent_2", "combination_type", "notes"]
    manifest = pd.DataFrame(all_rows, columns=columns)
    manifest.to_csv(out_dir / "generation2_manifest.csv", index=False, encoding="utf-8-sig")

    if manifest.empty:
        master = pd.DataFrame(columns=columns + ["source_stl", "source_name", "mouthpiece_id"])
    else:
        master = manifest.copy()
        master["source_stl"] = master["seed_stl"]
        master["source_name"] = master["seed_id"]
        master["mouthpiece_id"] = master["seed_id"]
    master.to_csv(out_dir / "master_manifest_variants.csv", index=False, encoding="utf-8-sig")

    plan.update({"selected_seed_count": int(len(seeds)), "selected_operations": ops, "percents": pct_values,
                 "combine_pairs": bool(args.combine_pairs), "smart_pairs": bool(args.smart_pairs),
                 "n_variants": int(len(manifest)), "failures": failures})
    (out_dir / "generation2_learning_plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    if manifest.empty:
        raise RuntimeError("Nenhuma variante foi gerada. Veja generation2_learning_plan.json em failures.")
    print("\n===== GERAÇÃO 2 CONCLUÍDA =====")
    print("Seeds:", len(seeds))
    print("Variantes:", len(manifest))
    print("Manifest:", out_dir / "generation2_manifest.csv")


if __name__ == "__main__":
    main()
