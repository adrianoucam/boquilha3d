# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path

def run(cmd):
    print("\n[CMD]", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluations", required=True)
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--top_k_seeds", type=int, default=5)
    ap.add_argument("--per_instrument", action="store_true")
    ap.add_argument("--percents", default="6,8,10,12,15")
    ap.add_argument("--operations", default="all")
    ap.add_argument("--combine_pairs", action="store_true")
    ap.add_argument("--smart_pairs", action="store_true")
    ap.add_argument("--invert_roof", action="store_true")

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
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    work = Path(args.work_dir); work.mkdir(parents=True, exist_ok=True)
    gen2_raw = work / "generation2_designspace_raw"
    gen2_refined = work / "generation2_designspace_table_tip_rails"
    eval_dir = work / "generation2_evaluation"
    musical_dir = work / "generation2_musical"

    generator = here / "generate_mouthpiece_generation2_learning.py"
    if not generator.exists():
        generator = here / "generate_mouthpiece_generation2_learning_fixed.py"

    gen_cmd = [sys.executable, str(generator), "--evaluations", args.evaluations,
               "--out_dir", str(gen2_raw), "--top_k_seeds", str(args.top_k_seeds),
               "--percents", args.percents, "--operations", args.operations]
    if args.per_instrument: gen_cmd.append("--per_instrument")
    if args.combine_pairs: gen_cmd.append("--combine_pairs")
    if args.smart_pairs: gen_cmd.append("--smart_pairs")
    if args.invert_roof: gen_cmd.append("--invert_roof")
    run(gen_cmd)

    refine_cmd = [
        sys.executable, str(here / "apply_table_tip_rail_refinement_batch.py"),
        "--input_dir", str(gen2_raw),
        "--out_dir", str(gen2_refined),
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

    eval_cmd = [sys.executable, str(here / "evaluate_mouthpiece_ai_luthier.py"),
                "--variants_dir", str(gen2_refined), "--out_dir", str(eval_dir),
                "--reed_type", args.reed_type, "--reed", str(args.reed),
                "--tip_opening", str(args.tip_opening), "--reed_width", str(args.reed_width),
                "--active_length", str(args.active_length), "--lip_damping", str(args.lip_damping),
                "--fundamental", str(args.fundamental), "--fs", str(args.fs),
                "--duration", str(args.duration), "--n_sections", str(args.n_sections),
                "--velocity_clip", str(args.velocity_clip), "--force_instrument", args.force_instrument,
                "--top_n", str(args.top_n)]
    if args.pressure is not None: eval_cmd += ["--pressure", str(args.pressure)]
    if args.auto_reed_width_by_instrument: eval_cmd.append("--auto_reed_width_by_instrument")
    if args.auto_fundamental_by_instrument: eval_cmd.append("--auto_fundamental_by_instrument")
    if args.copy_best: eval_cmd.append("--copy_best")
    run(eval_cmd)

    run([sys.executable, str(here / "postprocess_musical_analysis.py"),
         "--evaluations", str(eval_dir / "evaluations_all.csv"),
         "--out_dir", str(musical_dir), "--top_n", str(args.top_n)])

    print("\n===== PIPELINE GERAÇÃO 2 COM MESA/TIP/TRILHOS FINALIZADO =====")
    print("Designspace refinado:", gen2_refined)
    print("Avaliação:", eval_dir)
    print("Musical:", musical_dir)

if __name__ == "__main__":
    main()
