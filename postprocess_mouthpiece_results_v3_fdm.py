# -*- coding: utf-8 -*-
"""
postprocess_mouthpiece_results_v3_fdm.py

Pós-processador para a Plataforma de Luteria Computacional Assistida por IA.

Entrada:
    evaluations_all.csv gerado pelo avaliador em lote.

O que este script acrescenta:
1. Recalcula o NMI v2 com a fórmula solicitada:

   NMI = 0.25*IQB
       + 0.20*BLC
       + 0.15*Fluxo
       + 0.10*Reynolds
       + 0.10*SpectralCentroid
       + 0.10*Stability
       + 0.10*Printability

2. Aplica penalizações de manufatura FDM:
   - paredes potencialmente finas;
   - cantos/quinas difíceis;
   - regiões que exigem suporte excessivo.

3. Gera parâmetros de impressão 3D para cada STL:
   - altura de camada;
   - perímetros;
   - infill;
   - orientação sugerida;
   - suporte;
   - brim;
   - pós-processamento;
   - estratégia de vedação.

4. Gera arquivos:
   - evaluations_all_nmi_v2_fdm.csv
   - ranking_best_choices_nmi_v2_fdm.csv
   - fdm_print_profiles_by_candidate.csv
   - operation_importance_nmi_v2.csv
   - top10_analysis_summary.txt
   - operation_importance_nmi_v2.png

Uso:
    python postprocess_mouthpiece_results_v3_fdm.py ^
      --evaluations "avaliacao/evaluations_all.csv" ^
      --out_dir "avaliacao_v3_fdm" ^
      --top_n 20

Observação importante:
O arquivo STL de boquilha é "STereoLithography" / malha 3D.
Não confundir com STL de C++ (Standard Template Library).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def safe_num(s, default=np.nan):
    try:
        return pd.to_numeric(s, errors="coerce")
    except Exception:
        return default


def gaussian_score(x, target, sigma):
    x = pd.to_numeric(x, errors="coerce")
    return np.exp(-0.5 * ((x - target) / sigma) ** 2).fillna(0.5)


def clip01(x):
    return np.clip(pd.to_numeric(x, errors="coerce").fillna(0.5), 0, 1)


def compute_nmi_v2(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Componentes normalizados.
    out["nmi2_iqb_component"] = clip01(out.get("iqb_score", 50) / 100.0)
    out["nmi2_blc_component"] = clip01(out.get("blc_score", 50) / 100.0)
    out["nmi2_printability_component"] = clip01(out.get("printability_score", 50) / 100.0)

    if "nmi_flow_component" in out.columns:
        out["nmi2_flow_component"] = clip01(out["nmi_flow_component"])
    else:
        out["nmi2_flow_component"] = gaussian_score(out.get("mean_flow_l_s", 1.15), 1.15, 0.55)

    if "nmi_reynolds_component" in out.columns:
        out["nmi2_reynolds_component"] = clip01(out["nmi_reynolds_component"])
    else:
        out["nmi2_reynolds_component"] = gaussian_score(out.get("mean_reynolds", 75000), 75000, 50000)

    if "nmi_spectral_component" in out.columns:
        out["nmi2_spectral_component"] = clip01(out["nmi_spectral_component"])
    else:
        out["nmi2_spectral_component"] = gaussian_score(out.get("spectral_centroid_45_normalized", 9.5), 9.5, 2.2)

    if "nmi_geometry_stability_component" in out.columns:
        out["nmi2_stability_component"] = clip01(out["nmi_geometry_stability_component"])
    else:
        # Proxy: quanto menor a diferença entre velocidade média e máxima, maior estabilidade.
        mean_v = pd.to_numeric(out.get("mean_velocity_m_s", 80), errors="coerce")
        max_v = pd.to_numeric(out.get("max_velocity_m_s", 120), errors="coerce")
        out["nmi2_stability_component"] = clip01(mean_v / max_v.replace(0, np.nan))

    out["nmi_v2_base"] = 100.0 * (
        0.25 * out["nmi2_iqb_component"]
        + 0.20 * out["nmi2_blc_component"]
        + 0.15 * out["nmi2_flow_component"]
        + 0.10 * out["nmi2_reynolds_component"]
        + 0.10 * out["nmi2_spectral_component"]
        + 0.10 * out["nmi2_stability_component"]
        + 0.10 * out["nmi2_printability_component"]
    )

    # Penalizações FDM.
    # 1) Parede fina: sem análise volumétrica real, usamos throat component + garganta como proxy.
    throat_component = clip01(out.get("printability_throat_component", 0.5))
    throat_area = pd.to_numeric(out.get("throat_area_mm2_p05", np.nan), errors="coerce")
    throat_area_score = clip01((throat_area - 2.0) / 10.0)  # >12 mm² bom; <2 mm² crítico
    wall_proxy = clip01(0.65 * throat_component + 0.35 * throat_area_score)
    out["fdm_penalty_thin_walls"] = 10.0 * (1.0 - wall_proxy)

    # 2) Cantos difíceis: alta assimetria/alta perda BLC sugerem geometrias com quinas e transições ruins.
    rail_p95 = clip01(out.get("rail_asymmetry_p95", 0.5))
    bl_p95 = clip01(out.get("boundary_layer_loss_p95", 0.5))
    corner_risk = clip01(0.55 * rail_p95 + 0.45 * bl_p95)
    out["fdm_penalty_impossible_corners"] = 7.0 * corner_risk

    # 3) Suporte excessivo: usa transição throat-bore, assimetria e chamber muito ampla como proxies.
    transition_p95 = clip01(out.get("throat_transition_p95", 0.5))
    chamber = pd.to_numeric(out.get("chamber_area_mm2_p95", np.nan), errors="coerce")
    chamber_risk = clip01((chamber - chamber.quantile(0.40)) / max(chamber.quantile(0.95) - chamber.quantile(0.40), 1e-9))
    support_risk = clip01(0.40 * transition_p95 + 0.35 * rail_p95 + 0.25 * chamber_risk)
    out["fdm_penalty_excessive_support"] = 8.0 * support_risk

    out["fdm_total_penalty"] = (
        out["fdm_penalty_thin_walls"]
        + out["fdm_penalty_impossible_corners"]
        + out["fdm_penalty_excessive_support"]
    )

    out["nmi_v2_fdm_score"] = (out["nmi_v2_base"] - out["fdm_total_penalty"]).clip(lower=0, upper=100)

    def classify(v):
        if v >= 85:
            return "excelente_para_prototipo_fdm"
        if v >= 75:
            return "forte_candidata_fdm"
        if v >= 65:
            return "boa_candidata_validar_fdm"
        if v >= 50:
            return "regular_nao_prioritaria_fdm"
        return "descartar_ou_retrabalhar_fdm"

    out["candidate_class_nmi_v2_fdm"] = out["nmi_v2_fdm_score"].apply(classify)
    return out


def make_print_profile(row: pd.Series) -> dict:
    throat = float(row.get("throat_area_mm2_p05", np.nan))
    printability = float(row.get("printability_score", 70))
    penalty = float(row.get("fdm_total_penalty", 0))
    op1 = str(row.get("operation_1", ""))
    op2 = str(row.get("operation_2", ""))
    notes = str(row.get("notes", ""))

    # Defaults para PLA em FDM.
    profile = {
        "stl_name": row.get("stl_name"),
        "nmi_v2_fdm_score": row.get("nmi_v2_fdm_score"),
        "candidate_class_nmi_v2_fdm": row.get("candidate_class_nmi_v2_fdm"),
        "material": "PLA+ ou PLA Tough",
        "nozzle_mm": 0.40,
        "layer_height_mm": 0.10,
        "line_width_mm": 0.42,
        "wall_loops": 8,
        "top_bottom_layers": 10,
        "infill_percent": 100,
        "infill_pattern": "gyroid ou rectilinear",
        "print_speed_mm_s": 25,
        "outer_wall_speed_mm_s": 15,
        "nozzle_temp_c": "205-215",
        "bed_temp_c": "55-60",
        "cooling_percent": 80,
        "brim_mm": 8,
        "support": "tree_support_buildplate_only",
        "support_angle_deg": 50,
        "orientation": "vertical_tip_up_table_accessible",
        "postprocess_table": "lapear mesa em vidro com lixa 400/600/1200; conferir vedação com luz rasante",
        "sealing_strategy": "cianoacrilato fino interno/externo ou resina UV fina; curar 24h; relapear mesa",
        "quality_control": "teste de bolhas em água; teste de sucção com palheta; inspeção de trilhos",
    }

    # Ajustes para geometria crítica.
    if printability < 70 or penalty > 12:
        profile.update({
            "layer_height_mm": 0.08,
            "wall_loops": 10,
            "top_bottom_layers": 12,
            "print_speed_mm_s": 20,
            "outer_wall_speed_mm_s": 12,
            "support": "tree_support_touching_buildplate_with_interface",
            "brim_mm": 10,
            "quality_control": "obrigatório: teste de bolhas, teste de sucção, inspeção de mesa, medição de abertura",
        })

    # Garganta pequena pede mais perímetros e menor camada.
    if np.isfinite(throat) and throat < 5.0:
        profile.update({
            "layer_height_mm": 0.08,
            "wall_loops": max(profile["wall_loops"], 10),
            "print_speed_mm_s": min(profile["print_speed_mm_s"], 20),
            "sealing_strategy": "preferir resina UV fina na garganta e câmara; evitar excesso para não fechar throat",
        })

    # Operações de abertura/facing exigem controle da mesa.
    if "tip_opening" in op1 or "tip_opening" in op2 or "facing" in op1 or "facing" in op2:
        profile.update({
            "orientation": "mesa_para_cima_ou_45graus_para_reduzir_degraus_na_face",
            "postprocess_table": "lapear mesa obrigatoriamente; conferir facing com calibrador/folgas; evitar arredondar trilhos",
        })

    # Câmara oval/expandida costuma exigir atenção interna.
    if "chamber" in op1 or "chamber" in op2:
        profile.update({
            "support": "tree_support_buildplate_only; evitar suporte dentro da câmara se possível",
            "sealing_strategy": "aplicar selante muito fino na câmara; manter microtextura funcional, sem camada grossa",
        })

    return profile


def generate_print_profiles(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([make_print_profile(row) for _, row in df.iterrows()])


def operation_importance(df: pd.DataFrame) -> pd.DataFrame:
    # Compara média por operação contra média do original, se houver.
    original = df[df.get("variant_type", "") == "original"]
    baseline = float(original["nmi_v2_fdm_score"].mean()) if len(original) else float(df["nmi_v2_fdm_score"].median())

    rows = []
    for col_op, col_pct in [("operation_1", "percent_1"), ("operation_2", "percent_2")]:
        if col_op not in df.columns:
            continue
        for op, g in df.dropna(subset=[col_op]).groupby(col_op):
            if op in ["", "original", "nan"]:
                continue
            rows.append({
                "operation": op,
                "n": len(g),
                "mean_nmi_v2_fdm": float(g["nmi_v2_fdm_score"].mean()),
                "max_nmi_v2_fdm": float(g["nmi_v2_fdm_score"].max()),
                "gain_vs_original_or_median": float(g["nmi_v2_fdm_score"].mean() - baseline),
                "mean_percent": float(pd.to_numeric(g.get(col_pct, np.nan), errors="coerce").mean()),
            })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.groupby("operation", as_index=False).agg({
            "n": "sum",
            "mean_nmi_v2_fdm": "mean",
            "max_nmi_v2_fdm": "max",
            "gain_vs_original_or_median": "mean",
            "mean_percent": "mean",
        }).sort_values("mean_nmi_v2_fdm", ascending=False)
    return out


def write_summary(out_dir: Path, ranked: pd.DataFrame, opimp: pd.DataFrame):
    best = ranked.iloc[0]
    lines = []
    lines.append("ANÁLISE NMI v2 + FDM")
    lines.append("=" * 40)
    lines.append(f"Total avaliado: {len(ranked)}")
    lines.append(f"Melhor candidato: {best.get('stl_name')}")
    lines.append(f"NMI antigo: {best.get('nmi_score', np.nan):.2f}")
    lines.append(f"NMI v2 base: {best.get('nmi_v2_base', np.nan):.2f}")
    lines.append(f"Penalidade FDM: {best.get('fdm_total_penalty', np.nan):.2f}")
    lines.append(f"NMI v2 FDM: {best.get('nmi_v2_fdm_score', np.nan):.2f}")
    lines.append(f"Classe: {best.get('candidate_class_nmi_v2_fdm')}")
    lines.append("")
    lines.append("Top 10:")
    for i, (_, r) in enumerate(ranked.head(10).iterrows(), 1):
        lines.append(
            f"{i:02d}. {r.get('stl_name')} | "
            f"NMIv2FDM={r.get('nmi_v2_fdm_score', np.nan):.2f} | "
            f"IQB={r.get('iqb_score', np.nan):.2f} | BLC={r.get('blc_score', np.nan):.2f} | "
            f"Print={r.get('printability_score', np.nan):.2f} | "
            f"ops={r.get('operation_1')}+{r.get('operation_2')}"
        )
    lines.append("")
    lines.append("Operações com melhor média:")
    if not opimp.empty:
        for _, r in opimp.head(10).iterrows():
            lines.append(f"- {r['operation']}: média={r['mean_nmi_v2_fdm']:.2f}, máx={r['max_nmi_v2_fdm']:.2f}, n={int(r['n'])}")
    (out_dir / "top10_analysis_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def plot_operation_importance(opimp: pd.DataFrame, out_path: Path):
    if opimp.empty:
        return
    top = opimp.sort_values("mean_nmi_v2_fdm", ascending=True).tail(15)
    plt.figure(figsize=(10, 7))
    plt.barh(top["operation"], top["mean_nmi_v2_fdm"])
    plt.xlabel("Média NMI v2 FDM")
    plt.ylabel("Operação")
    plt.title("Importância média das modificações")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluations", required=True, help="Arquivo evaluations_all.csv")
    parser.add_argument("--out_dir", required=True, help="Pasta de saída")
    parser.add_argument("--top_n", type=int, default=20)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.evaluations)
    df2 = compute_nmi_v2(df)
    ranked = df2.sort_values("nmi_v2_fdm_score", ascending=False).copy()
    profiles = generate_print_profiles(ranked)
    opimp = operation_importance(df2)

    df2.to_csv(out_dir / "evaluations_all_nmi_v2_fdm.csv", index=False, encoding="utf-8-sig")
    ranked.head(args.top_n).to_csv(out_dir / "ranking_best_choices_nmi_v2_fdm.csv", index=False, encoding="utf-8-sig")
    profiles.to_csv(out_dir / "fdm_print_profiles_by_candidate.csv", index=False, encoding="utf-8-sig")
    opimp.to_csv(out_dir / "operation_importance_nmi_v2.csv", index=False, encoding="utf-8-sig")

    best = ranked.iloc[0].to_dict()
    (out_dir / "best_choice_nmi_v2_fdm.json").write_text(json.dumps(best, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    write_summary(out_dir, ranked, opimp)
    plot_operation_importance(opimp, out_dir / "operation_importance_nmi_v2.png")

    print("Arquivos gerados:")
    for name in [
        "evaluations_all_nmi_v2_fdm.csv",
        "ranking_best_choices_nmi_v2_fdm.csv",
        "fdm_print_profiles_by_candidate.csv",
        "operation_importance_nmi_v2.csv",
        "best_choice_nmi_v2_fdm.json",
        "top10_analysis_summary.txt",
        "operation_importance_nmi_v2.png",
    ]:
        print(out_dir / name)


if __name__ == "__main__":
    main()
