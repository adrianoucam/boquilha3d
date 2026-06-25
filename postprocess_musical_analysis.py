# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from musical_perception_layer import apply_musical_perception
from fdm_print_profile import fdm_penalties, generate_print_profiles

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluations", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--top_n", type=int, default=30)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.evaluations)
    if "musician_perception_score" not in df.columns:
        df = apply_musical_perception(df)

    # NMI FDM penalizado se ainda não existir.
    if "nmi_fdm_penalized" not in df.columns:
        penalties = df.apply(lambda r: fdm_penalties(r.to_dict()), axis=1, result_type="expand")
        df = pd.concat([df, penalties], axis=1)
        df["nmi_fdm_penalized"] = (df["nmi_score"] - df["fdm_total_penalty"]).clip(0, 100)

    df = df.sort_values("acoustic_musical_score", ascending=False)
    df.to_csv(out / "evaluations_all_musical.csv", index=False, encoding="utf-8-sig")
    df.head(args.top_n).to_csv(out / "musical_perception_ranking.csv", index=False, encoding="utf-8-sig")
    df.groupby("instrument", dropna=False).head(1).to_csv(out / "best_by_instrument_musical.csv", index=False, encoding="utf-8-sig")
    generate_print_profiles(df.head(args.top_n)).to_csv(out / "fdm_print_profiles_by_candidate.csv", index=False, encoding="utf-8-sig")
    best = df.iloc[0].to_dict()
    (out / "best_choice_musical.json").write_text(json.dumps(best, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    ops = []
    for col in ["operation_1", "operation_2"]:
        if col in df.columns:
            g = df.dropna(subset=[col]).groupby(col)["acoustic_musical_score"].agg(["mean", "max", "count"]).reset_index().rename(columns={col: "operation"})
            ops.append(g)
    if ops:
        opdf = pd.concat(ops).groupby("operation", as_index=False).agg({"mean":"mean","max":"max","count":"sum"}).sort_values("mean", ascending=False)
        opdf.to_csv(out / "operation_importance_musical.csv", index=False, encoding="utf-8-sig")
        top = opdf.sort_values("mean").tail(15)
        plt.figure(figsize=(10, 7))
        plt.barh(top["operation"], top["mean"])
        plt.title("Importância média das operações - percepção musical")
        plt.xlabel("Média Acoustic-Musical Score")
        plt.tight_layout()
        plt.savefig(out / "operation_importance_musical.png", dpi=160)
        plt.close()

    text = [
        "ANÁLISE MUSICAL",
        "="*40,
        f"Total: {len(df)}",
        f"Melhor: {best.get('stl_name')}",
        f"Instrumento: {best.get('instrument')}",
        f"AMS: {best.get('acoustic_musical_score'):.2f}",
        f"MPS: {best.get('musician_perception_score'):.2f}",
        f"Resumo: {best.get('musician_summary')}",
        f"Uso: {best.get('recommended_use_case')}",
    ]
    (out / "top_musical_summary.txt").write_text("\n".join(text), encoding="utf-8")

if __name__ == "__main__":
    main()
