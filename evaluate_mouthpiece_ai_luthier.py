# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict
import numpy as np
import pandas as pd

from stl_geometry_core import analyse_stl_geometry, stable_id
from reed_model import ReedModalModel, REED_LIBRARY
from acoustic_indices import (
    RHO_AIR, MU_AIR, synthesize_sound, stationary_part_by_energy, fft_analysis,
    harmonic_table, spectral_centroid_45, compute_blc_score, compute_iqb_index,
    compute_printability_score, compute_nmi
)
from mouthpiece_instrument_classifier import classify_instrument, infer_reed_width_mm, default_fundamental_hz
from musical_perception_layer import apply_musical_perception
from fdm_print_profile import fdm_penalties, generate_print_profiles

@dataclass
class EvalConfig:
    reed_type: str = "legere"
    reed_strength: float = 3.0
    tip_opening_mm: float = 1.10
    reed_width_mm: float = 14.0
    active_length_mm: float = 28.0
    lip_damping: float = 1.0
    pressure_pa: Optional[float] = None
    fundamental_hz: float = 220.0
    fs: int = 50000
    duration: float = 0.25
    n_sections: int = 180
    velocity_clip_m_s: float = 120.0
    force_instrument: str = "auto"
    auto_reed_width_by_instrument: bool = False
    auto_fundamental_by_instrument: bool = False

def evaluate_stl(stl_path: Path, config: EvalConfig, original_metrics: Optional[Dict] = None):
    mesh, sections, geom, signature = analyse_stl_geometry(stl_path, config.n_sections)
    inst = classify_instrument(stl_path.name, geom, config.force_instrument)
    if config.auto_reed_width_by_instrument:
        config = EvalConfig(**{**config.__dict__, "reed_width_mm": infer_reed_width_mm(inst["instrument"], config.reed_width_mm)})
    if config.auto_fundamental_by_instrument:
        config = EvalConfig(**{**config.__dict__, "fundamental_hz": default_fundamental_hz(inst["instrument"], config.fundamental_hz)})

    reed = ReedModalModel(config.reed_type, config.reed_strength, config.tip_opening_mm, config.reed_width_mm, config.active_length_mm, config.lip_damping)
    p0 = reed.pressure_threshold_pa()
    pressure = float(config.pressure_pa) if config.pressure_pa is not None else p0 * 1.75

    t, tip_disp, opening, reed_area = reed.simulate(pressure, config.fs, config.duration, config.fundamental_hz)
    velocity_tip = 0.65 * np.sqrt(2.0 * pressure / RHO_AIR)
    flow = reed_area * velocity_tip

    local_area_m2 = np.maximum(sections["area_mm2"].to_numpy() * 1e-6, 1e-12)
    mean_area_m2 = float(np.mean(local_area_m2))
    velocity_local = np.clip(velocity_tip * (mean_area_m2 / local_area_m2), 0, config.velocity_clip_m_s)
    hydraulic_diameter_m = 2.0 * np.sqrt(local_area_m2 / np.pi)
    reynolds = RHO_AIR * velocity_local * hydraulic_diameter_m / MU_AIR
    dynamic_pressure = 0.5 * RHO_AIR * velocity_local**2

    _, signal = synthesize_sound(flow, reed, config.fundamental_hz, config.fs, geom["helmholtz_frequency_hz"])
    freqs, amp = fft_analysis(stationary_part_by_energy(signal), config.fs)
    harmonics = harmonic_table(freqs, amp, config.fundamental_hz)
    sc45 = spectral_centroid_45(harmonics, config.fundamental_hz)

    result = {
        "run_id": stable_id(str(stl_path.resolve())),
        "stl_file": str(stl_path),
        "stl_name": stl_path.name,
        **inst,
        "reed_type": config.reed_type,
        "reed_strength": config.reed_strength,
        "tip_opening_mm": config.tip_opening_mm,
        "pressure_threshold_pa": p0,
        "pressure_used_pa": pressure,
        "fundamental_hz": config.fundamental_hz,
        "velocity_tip_m_s": float(velocity_tip),
        "mean_velocity_m_s": float(np.mean(velocity_local)),
        "max_velocity_m_s": float(np.max(velocity_local)),
        "mean_dynamic_pressure_pa": float(np.mean(dynamic_pressure)),
        "max_dynamic_pressure_pa": float(np.max(dynamic_pressure)),
        "mean_reynolds": float(np.mean(reynolds)),
        "max_reynolds": float(np.max(reynolds)),
        "mean_flow_l_s": float(np.mean(flow) * 1000.0),
        "max_flow_l_s": float(np.max(flow) * 1000.0),
        "mean_opening_mm": float(np.mean(opening) * 1000.0),
        "min_opening_mm": float(np.min(opening) * 1000.0),
        "max_tip_displacement_mm": float(np.max(tip_disp) * 1000.0),
        "spectral_centroid_45_normalized": sc45,
        **geom,
        **reed.summary(),
    }
    result.update(compute_blc_score(result))
    result.update(compute_iqb_index(result))
    result.update(compute_printability_score(result))
    result.update(compute_nmi(result, original_metrics))
    result.update(fdm_penalties(result))
    result["nmi_fdm_penalized"] = max(0.0, min(100.0, result["nmi_score"] - result["fdm_total_penalty"]))
    return result, signature

def discover_stls(path: Path):
    rows = []
    master = path / "master_manifest_variants.csv"
    manifests = sorted(path.rglob("manifest_variants.csv"))
    if master.exists():
        df = pd.read_csv(master)
        for _, r in df.iterrows():
            rows.append({**r.to_dict(), "stl_path": r["variant_stl"], "variant_type": "variant"})
        for p in sorted(path.rglob("original/*.stl")):
            rows.append({"stl_path": str(p), "variant_type": "original", "mouthpiece_id": p.parent.parent.name, "operation_1": "original", "percent_1": 0})
    elif manifests:
        for mf in manifests:
            df = pd.read_csv(mf)
            for _, r in df.iterrows():
                rows.append({**r.to_dict(), "stl_path": r["variant_stl"], "variant_type": "variant"})
            for p in sorted((mf.parent / "original").glob("*.stl")):
                rows.append({"stl_path": str(p), "variant_type": "original", "mouthpiece_id": mf.parent.name, "operation_1": "original", "percent_1": 0})
    else:
        for p in sorted(path.rglob("*.stl")):
            rows.append({"stl_path": str(p), "variant_type": "original" if "original" in p.parts else "variant", "mouthpiece_id": p.parent.name})
    if not rows:
        raise FileNotFoundError(f"Nenhum STL encontrado em {path}")
    return pd.DataFrame(rows).drop_duplicates(subset=["stl_path"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--reed_type", default="legere", choices=list(REED_LIBRARY))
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

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    sig_dir = out / "signatures"; sig_dir.mkdir(exist_ok=True)

    config = EvalConfig(
        reed_type=args.reed_type, reed_strength=args.reed, tip_opening_mm=args.tip_opening,
        reed_width_mm=args.reed_width, active_length_mm=args.active_length, lip_damping=args.lip_damping,
        pressure_pa=args.pressure, fundamental_hz=args.fundamental, fs=args.fs, duration=args.duration,
        n_sections=args.n_sections, velocity_clip_m_s=args.velocity_clip,
        force_instrument=args.force_instrument, auto_reed_width_by_instrument=args.auto_reed_width_by_instrument,
        auto_fundamental_by_instrument=args.auto_fundamental_by_instrument
    )

    stls = discover_stls(Path(args.variants_dir))
    original_by_mid = {}
    rows = []

    # originals first
    for _, meta in stls[stls["variant_type"].eq("original")].iterrows():
        p = Path(str(meta["stl_path"]))
        try:
            res, sig = evaluate_stl(p, config, None)
            mid = str(meta.get("mouthpiece_id", p.stem))
            original_by_mid[mid] = res
            np.save(sig_dir / f"{res['run_id']}_signature.npy", sig)
            rows.append({**meta.to_dict(), **res})
            print("[OK ORIGINAL]", p.name, res["instrument"])
        except Exception as e:
            rows.append({**meta.to_dict(), "error": str(e)})

    for _, meta in stls[~stls["variant_type"].eq("original")].iterrows():
        p = Path(str(meta["stl_path"]))
        mid = str(meta.get("mouthpiece_id", p.parent.parent.name if p.parent.name == "variants" else p.stem))
        try:
            res, sig = evaluate_stl(p, config, original_by_mid.get(mid))
            np.save(sig_dir / f"{res['run_id']}_signature.npy", sig)
            rows.append({**meta.to_dict(), **res})
            print("[OK]", p.name, res["instrument"], f"NMI={res['nmi_score']:.2f}")
        except Exception as e:
            rows.append({**meta.to_dict(), "error": str(e)})

    df = pd.DataFrame(rows)
    df = apply_musical_perception(df)
    df = df.sort_values("acoustic_musical_score", ascending=False)
    df.to_csv(out / "evaluations_all.csv", index=False, encoding="utf-8-sig")
    df.head(args.top_n).to_csv(out / "ranking_best_choices.csv", index=False, encoding="utf-8-sig")
    df.groupby("instrument", dropna=False).head(1).to_csv(out / "best_by_instrument.csv", index=False, encoding="utf-8-sig")
    generate_print_profiles(df.head(args.top_n)).to_csv(out / "fdm_print_profiles_by_candidate.csv", index=False, encoding="utf-8-sig")

    best = df.iloc[0].to_dict()
    (out / "best_choice.json").write_text(json.dumps(best, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    summary = [
        "MELHOR CANDIDATA - IA LUTHIER",
        "="*40,
        f"STL: {best.get('stl_name')}",
        f"Instrumento: {best.get('instrument')} conf={best.get('instrument_confidence')}",
        f"AMS: {best.get('acoustic_musical_score'):.2f}",
        f"MPS: {best.get('musician_perception_score'):.2f}",
        f"NMI: {best.get('nmi_score'):.2f}",
        f"IQB: {best.get('iqb_score'):.2f} | BLC: {best.get('blc_score'):.2f} | Print: {best.get('printability_score'):.2f}",
        f"Percepção: {best.get('musician_summary')}",
        f"Uso recomendado: {best.get('recommended_use_case')}",
        "",
        "Interpretação:",
        "- brilho alto = maior centróide espectral e harmônicos superiores mais fortes",
        "- resistência baixa = fluxo mais livre e throat menos crítico",
        "- projeção alta = combinação de Reynolds, SC45 e velocidade útil",
        "- estabilidade alta = menor assimetria, menor perda BLC e transição throat-bore suave",
    ]
    (out / "best_choice_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    if args.copy_best:
        bdir = out / "best_choice"; bdir.mkdir(exist_ok=True)
        src = Path(best["stl_file"])
        if src.exists():
            shutil.copy2(src, bdir / src.name)
    print("\nArquivos salvos em:", out)

if __name__ == "__main__":
    main()
