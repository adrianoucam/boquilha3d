# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path

def run(cmd):
    print("\n[CMD]", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--input_dir", default=None)
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--percents", default="3,5,10")
    ap.add_argument("--operations", default="parabolic_baffle,chamber_expand,oval_chamber,tip_opening_open,facing_longer,venturi_smooth,rail_rounding")
    ap.add_argument("--combine_pairs", action="store_true")
    ap.add_argument("--max_variants_per_stl", type=int, default=300)
    ap.add_argument("--invert_roof", action="store_true")

    # Novos parâmetros geométricos reais.
    ap.add_argument("--facing_length", type=float, default=25.0)
    ap.add_argument("--base_tip_opening", type=float, default=1.10)
    ap.add_argument("--facing_ellipse_a", type=float, default=200.0)
    ap.add_argument("--facing_ellipse_b", type=float, default=200.0)
    ap.add_argument("--table_side", default="auto", choices=["auto", "floor", "roof"])
    ap.add_argument("--table_direction", type=float, default=-1.0)
    ap.add_argument("--rail_width_frac", type=float, default=0.68)
    ap.add_argument("--rail_micro_radius", type=float, default=0.18)
    ap.add_argument("--require_watertight", action="store_true")

    ap.add_argument("--reed_type", default="legere")
    ap.add_argument("--reed", type=float, default=3.0)
    ap.add_argument("--tip_opening", type=float, default=1.10)
    ap.add_argument("--reed_width", type=float, default=14.0)
    ap.add_argument("--active_length", type=float, default=28.0)
    ap.add_argument("--lip_damping", type=float, default=1.0)
    ap.add_argument("--pressure", type=float, default=None)
    ap.add_argument("--fundamental", type=float, default=220.0)
    ap.add_argument("--fs", type=int, default=50000)
    ap.add_argument("--duration", type=float, default=0.25)
    ap.add_argument("--n_sections", type=int, default=180)
    ap.add_argument("--velocity_clip", type=float, default=120.0)
    ap.add_argument("--force_instrument", default="auto")
    ap.add_argument("--auto_reed_width_by_instrument", action="store_true")
    ap.add_argument("--auto_fundamental_by_instrument", action="store_true")
    ap.add_argument("--top_n", type=int, default=30)
    ap.add_argument("--copy_best", action="store_true")
    ap.add_argument("--postprocess", action="store_true")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    work = Path(args.work_dir); work.mkdir(parents=True, exist_ok=True)
    variants_raw = work / "designspace_variants_raw"
    variants_refined = work / "designspace_variants_table_tip_rails"
    eval_dir = work / "evaluation_results"
    musical_dir = work / "evaluation_results_musical"

    gen_script = here / "generate_mouthpiece_designspace_variants_v2.py"
    refine_script = here / "apply_table_tip_rail_refinement_batch.py"
    eval_script = here / "evaluate_mouthpiece_ai_luthier.py"
    post_script = here / "postprocess_musical_analysis.py"

    gen_cmd = [
        sys.executable, str(gen_script),
        "--out_dir", str(variants_raw),
        "--percents", args.percents,
        "--operations", args.operations,
        "--max_variants_per_stl", str(args.max_variants_per_stl),
    ]
    if args.input: gen_cmd += ["--input", args.input]
    if args.input_dir: gen_cmd += ["--input_dir", args.input_dir]
    if args.combine_pairs: gen_cmd += ["--combine_pairs"]
    if args.invert_roof: gen_cmd += ["--invert_roof"]
    run(gen_cmd)

    refine_cmd = [
        sys.executable, str(refine_script),
        "--input_dir", str(variants_raw),
        "--out_dir", str(variants_refined),
        "--facing_length", str(args.facing_length),
        "--tip_opening", str(args.base_tip_opening),
        "--ellipse_a", str(args.facing_ellipse_a),
        "--ellipse_b", str(args.facing_ellipse_b),
        "--table_side", args.table_side,
        "--table_direction", str(args.table_direction),
        "--rail_width_frac", str(args.rail_width_frac),
        "--rail_micro_radius", str(args.rail_micro_radius),
    ]
    if args.require_watertight:
        refine_cmd.append("--require_watertight")
    run(refine_cmd)

    eval_cmd = [
        sys.executable, str(eval_script), "--variants_dir", str(variants_refined), "--out_dir", str(eval_dir),
        "--reed_type", args.reed_type, "--reed", str(args.reed), "--tip_opening", str(args.tip_opening),
        "--reed_width", str(args.reed_width), "--active_length", str(args.active_length),
        "--lip_damping", str(args.lip_damping), "--fundamental", str(args.fundamental),
        "--fs", str(args.fs), "--duration", str(args.duration), "--n_sections", str(args.n_sections),
        "--velocity_clip", str(args.velocity_clip), "--force_instrument", args.force_instrument,
        "--top_n", str(args.top_n)
    ]
    if args.pressure is not None: eval_cmd += ["--pressure", str(args.pressure)]
    if args.auto_reed_width_by_instrument: eval_cmd += ["--auto_reed_width_by_instrument"]
    if args.auto_fundamental_by_instrument: eval_cmd += ["--auto_fundamental_by_instrument"]
    if args.copy_best: eval_cmd += ["--copy_best"]
    run(eval_cmd)

    if args.postprocess:
        run([sys.executable, str(post_script), "--evaluations", str(eval_dir / "evaluations_all.csv"), "--out_dir", str(musical_dir), "--top_n", str(args.top_n)])

    print("\n===== PIPELINE COM MESA/TIP/TRILHOS FINALIZADO =====")
    print("Variações brutas:", variants_raw)
    print("Variações refinadas:", variants_refined)
    print("Avaliações:", eval_dir)
    if args.postprocess:
        print("Análise musical:", musical_dir)

if __name__ == "__main__":
    main()
