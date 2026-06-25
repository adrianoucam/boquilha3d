# -*- coding: utf-8 -*-
"""
apply_table_tip_rail_refinement_batch.py

Pós-processa STLs gerados pelo pipeline:
- melhora mesa com facing elíptico;
- ajusta tip opening;
- melhora trilhos;
- exporta malha com reparo não-voxel;
- atualiza manifests para avaliação posterior.

Funciona sobre:
1) designspace_variants/ com master_manifest_variants.csv
2) generation2_designspace/ com generation2_manifest.csv ou master_manifest_variants.csv
3) pasta qualquer com STL

Uso:
python apply_table_tip_rail_refinement_batch.py ^
  --input_dir "experimento/designspace_variants" ^
  --out_dir "experimento/designspace_variants_facing_refined" ^
  --facing_length 25 ^
  --tip_opening 1.10 ^
  --ellipse_a 200 ^
  --ellipse_b 200 ^
  --table_side auto ^
  --rail_micro_radius 0.18
"""

from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import pandas as pd

from mouthpiece_table_tip_rail_tools import FacingRailConfig, export_refined_stl


def find_manifest(input_dir: Path):
    for name in ["master_manifest_variants.csv", "generation2_manifest.csv", "manifest_variants.csv"]:
        p = input_dir / name
        if p.exists():
            return p
    found = sorted(input_dir.rglob("manifest_variants.csv"))
    return found[0] if found else None


def stl_column(df: pd.DataFrame):
    for c in ["variant_stl", "stl_file", "stl_path", "source_stl", "seed_stl"]:
        if c in df.columns:
            return c
    return None


def refine_manifest(input_dir: Path, out_dir: Path, cfg: FacingRailConfig):
    manifest = find_manifest(input_dir)
    rows_report = []

    if manifest is None:
        # pasta simples com STL
        stls = sorted(input_dir.rglob("*.stl"))
        out_stls = []
        for stl in stls:
            rel = stl.relative_to(input_dir)
            out_stl = out_dir / rel.parent / f"{stl.stem}__facing_tip_rails.stl"
            try:
                rep = export_refined_stl(stl, out_stl, cfg)
                rows_report.append({
                    "input_stl": str(stl),
                    "output_stl": str(out_stl),
                    "ok": True,
                    "is_watertight": rep["mesh_quality_after_repair"].get("is_watertight"),
                    "open_edges_count": rep["mesh_quality_after_repair"].get("open_edges_count"),
                })
                out_stls.append({"variant_stl": str(out_stl), "source_stl": str(stl), "operation_1": "table_tip_rail_refinement"})
            except Exception as e:
                rows_report.append({"input_stl": str(stl), "output_stl": str(out_stl), "ok": False, "error": str(e)})
        pd.DataFrame(out_stls).to_csv(out_dir / "master_manifest_variants.csv", index=False, encoding="utf-8-sig")
        return rows_report

    df = pd.read_csv(manifest)
    df_out = df.copy()

    # Coluna principal das variantes.
    col = stl_column(df)
    if col is None:
        raise ValueError(f"Não encontrei coluna de STL em {manifest}")

    new_paths = []
    for i, row in df.iterrows():
        raw = Path(str(row[col]))
        stl = raw if raw.exists() else (manifest.parent / raw)
        if not stl.exists():
            # tenta só pelo nome
            candidates = list(input_dir.rglob(raw.name))
            stl = candidates[0] if candidates else raw

        rel_name = f"{Path(str(stl)).stem}__facing_tip_rails.stl"
        sub = "variants"
        if "seed_id" in row and pd.notna(row.get("seed_id")):
            sub = f"variants/{row.get('seed_id')}"
        out_stl = out_dir / sub / rel_name

        try:
            rep = export_refined_stl(stl, out_stl, cfg)
            rows_report.append({
                "input_stl": str(stl),
                "output_stl": str(out_stl),
                "ok": True,
                "is_watertight": rep["mesh_quality_after_repair"].get("is_watertight"),
                "open_edges_count": rep["mesh_quality_after_repair"].get("open_edges_count"),
                "nonmanifold_edges_count": rep["mesh_quality_after_repair"].get("nonmanifold_edges_count"),
            })
            new_paths.append(str(out_stl))
        except Exception as e:
            rows_report.append({"input_stl": str(stl), "output_stl": str(out_stl), "ok": False, "error": str(e)})
            new_paths.append(str(stl))

    # Atualiza manifesto de variantes.
    df_out[col] = new_paths
    if col != "variant_stl":
        df_out["variant_stl"] = new_paths

    # Mantém metadados.
    df_out["table_tip_rail_refined"] = True
    df_out["facing_length_mm"] = cfg.facing_length_mm
    df_out["tip_opening_enforced_mm"] = cfg.tip_opening_mm
    df_out["facing_ellipse_a"] = cfg.ellipse_a
    df_out["facing_ellipse_b"] = cfg.ellipse_b
    df_out["rail_micro_radius_mm"] = cfg.rail_micro_radius_mm

    out_dir.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_dir / "master_manifest_variants.csv", index=False, encoding="utf-8-sig")

    # Copia originais, se existirem, também refinados para comparação.
    for orig in input_dir.rglob("original/*.stl"):
        out_orig = out_dir / orig.relative_to(input_dir).parent / f"{orig.stem}__facing_tip_rails.stl"
        try:
            export_refined_stl(orig, out_orig, cfg)
        except Exception:
            try:
                out_orig.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(orig, out_orig)
            except Exception:
                pass

    return rows_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--facing_length", type=float, default=25.0)
    ap.add_argument("--tip_opening", type=float, default=1.10)
    ap.add_argument("--ellipse_a", type=float, default=200.0)
    ap.add_argument("--ellipse_b", type=float, default=200.0)
    ap.add_argument("--table_side", default="auto", choices=["auto", "floor", "roof"])
    ap.add_argument("--table_direction", type=float, default=-1.0)
    ap.add_argument("--rail_width_frac", type=float, default=0.68)
    ap.add_argument("--rail_micro_radius", type=float, default=0.18)
    ap.add_argument("--no_meshfix", action="store_true")
    ap.add_argument("--require_watertight", action="store_true")
    args = ap.parse_args()

    cfg = FacingRailConfig(
        facing_length_mm=args.facing_length,
        tip_opening_mm=args.tip_opening,
        ellipse_a=args.ellipse_a,
        ellipse_b=args.ellipse_b,
        table_side=args.table_side,
        table_direction=args.table_direction,
        rail_width_frac=args.rail_width_frac,
        rail_micro_radius_mm=args.rail_micro_radius,
        use_meshfix=not args.no_meshfix,
        require_watertight=args.require_watertight,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = refine_manifest(Path(args.input_dir), out_dir, cfg)
    pd.DataFrame(rows).to_csv(out_dir / "table_tip_rail_refinement_report.csv", index=False, encoding="utf-8-sig")

    print("\n===== REFINAMENTO MESA/TIP/TRILHOS CONCLUÍDO =====")
    print("Entrada:", args.input_dir)
    print("Saída:", args.out_dir)
    print("Manifest:", out_dir / "master_manifest_variants.csv")
    print("Relatório:", out_dir / "table_tip_rail_refinement_report.csv")


if __name__ == "__main__":
    main()
