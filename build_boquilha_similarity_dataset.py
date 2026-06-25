# -*- coding: utf-8 -*-
"""
build_boquilha_similarity_dataset.py

Cria um dataset único a partir dos CSVs exportados pelo visualizador/simulador de boquilhas
(*_summary.csv, *_iqb_index.csv, *_harmonics_45.csv) e compara cada STL simulado com
referências comerciais de abertura de ponta e com outras simulações.

Uso:
    python build_boquilha_similarity_dataset.py --sim_dir "E:\bc_niteroi_rj\boquilhas\resultados" --out dataset_boquilhas

Entradas esperadas:
    mouthpiece_reference_seed.csv
    reed_reference_seed.csv

Saídas:
    dataset_boquilhas_simulation_runs.csv
    dataset_boquilhas_similarity_pairs.csv
    dataset_boquilhas_clusters.csv
    dataset_boquilhas_nearest_commercial_refs.csv
"""

import argparse
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
    from sklearn.cluster import KMeans
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False


FEATURES = [
    "tip_opening_mm",
    "pressure_used_pa",
    "fundamental_hz",
    "helmholtz_frequency_hz",
    "mean_flow_l_s",
    "max_flow_l_s",
    "mean_velocity_m_s",
    "max_velocity_m_s",
    "mean_reynolds",
    "max_reynolds",
    "mean_dynamic_pressure_pa",
    "max_dynamic_pressure_pa",
    "spectral_centroid_45_normalized",
    "iqb_score",
    "throat_area_mm2_p05",
    "chamber_area_mm2_p95",
    "cavity_volume_est_mm3",
    "throat_length_mm",
    "length_mm",
    "reed_mass_total_g",
    "reed_E_gpa",
    "reed_modal_mass_1_kg",
    "reed_brightness_mass_factor",
]


def stable_id(text):
    return hashlib.md5(str(text).encode("utf-8")).hexdigest()[:12]


def read_first_csv(path):
    df = pd.read_csv(path)
    if len(df) == 0:
        return {}
    return df.iloc[0].to_dict()


def infer_instrument(row):
    stl = str(row.get("stl", "")).lower()
    if "baritone" in stl or "baritono" in stl or "bari" in stl:
        return "baritone_sax"
    if "alto" in stl:
        return "alto_sax"
    if "soprano" in stl:
        return "soprano_sax"
    if "clarinet" in stl or "clarinete" in stl:
        return "bass_clarinet" if "bass" in stl or "baixo" in stl else "clarinet"
    return "tenor_sax"


def load_simulations(sim_dir):
    sim_dir = Path(sim_dir)
    summaries = sorted(sim_dir.rglob("*_summary.csv"))
    rows = []

    for f in summaries:
        row = read_first_csv(f)
        if not row:
            continue
        row["source_summary_csv"] = str(f)
        row["run_name"] = f.name.replace("_summary.csv", "")
        row["run_id"] = stable_id(str(f.resolve()))

        # Add IQB if separate CSV exists
        iqb_file = f.with_name(f.name.replace("_summary.csv", "_iqb_index.csv"))
        if iqb_file.exists():
            iqb = read_first_csv(iqb_file)
            for k, v in iqb.items():
                if k not in row or pd.isna(row.get(k)):
                    row[k] = v

        row["instrument"] = infer_instrument(row)
        rows.append(row)

    if not rows:
        raise FileNotFoundError(f"Nenhum *_summary.csv encontrado em {sim_dir}")

    df = pd.DataFrame(rows)
    return df


def normalize_numeric(df, cols):
    X = df[cols].copy()
    for c in cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")
        X[c] = X[c].fillna(X[c].median() if X[c].notna().any() else 0)
    return X


def add_nearest_reference(sim_df, ref_df):
    out_rows = []
    sim_df = sim_df.copy()
    for _, row in sim_df.iterrows():
        instr = row.get("instrument")
        tip = pd.to_numeric(row.get("tip_opening_mm"), errors="coerce")
        candidates = ref_df[ref_df["instrument"] == instr].copy()
        if candidates.empty or pd.isna(tip):
            out_rows.append({
                "run_id": row["run_id"],
                "nearest_reference": None,
                "nearest_reference_tip_mm": np.nan,
                "tip_distance_mm": np.nan,
            })
            continue
        candidates["tip_distance_mm"] = (candidates["tip_opening_mm"] - tip).abs()
        best = candidates.sort_values("tip_distance_mm").iloc[0]
        out_rows.append({
            "run_id": row["run_id"],
            "nearest_reference": f"{best['brand']} {best['model_family']} {best['model']}",
            "nearest_reference_tip_mm": best["tip_opening_mm"],
            "tip_distance_mm": best["tip_distance_mm"],
            "nearest_reference_source": best["source_file"],
        })
    nearest = pd.DataFrame(out_rows)
    return sim_df.merge(nearest, on="run_id", how="left")


def compute_similarity(sim_df, out_prefix):
    cols = [c for c in FEATURES if c in sim_df.columns]
    X = normalize_numeric(sim_df, cols)

    if HAS_SKLEARN:
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        cos = cosine_similarity(Xs)
        dist = euclidean_distances(Xs)
    else:
        Xs = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
        arr = Xs.to_numpy()
        norm = np.linalg.norm(arr, axis=1, keepdims=True)
        arrn = arr / np.maximum(norm, 1e-12)
        cos = arrn @ arrn.T
        dist = np.sqrt(((arr[:,None,:] - arr[None,:,:]) ** 2).sum(axis=2))

    pairs = []
    for i in range(len(sim_df)):
        for j in range(i+1, len(sim_df)):
            pairs.append({
                "run_id_a": sim_df.iloc[i]["run_id"],
                "run_name_a": sim_df.iloc[i].get("run_name"),
                "run_id_b": sim_df.iloc[j]["run_id"],
                "run_name_b": sim_df.iloc[j].get("run_name"),
                "cosine_similarity": float(cos[i, j]),
                "euclidean_distance_z": float(dist[i, j]),
            })

    pairs_df = pd.DataFrame(pairs).sort_values("cosine_similarity", ascending=False) if pairs else pd.DataFrame()

    clusters = sim_df[["run_id", "run_name"]].copy()
    if len(sim_df) >= 3 and HAS_SKLEARN:
        k = min(4, max(2, int(round(np.sqrt(len(sim_df))))))
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        clusters["cluster_id"] = model.fit_predict(Xs)
    else:
        clusters["cluster_id"] = 0

    return pairs_df, clusters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim_dir", required=True, help="Pasta com CSVs exportados pelo simulador.")
    parser.add_argument("--out", default="dataset_boquilhas", help="Prefixo de saída.")
    parser.add_argument("--mouthpiece_ref", default="mouthpiece_reference_seed.csv")
    parser.add_argument("--reed_ref", default="reed_reference_seed.csv")
    args = parser.parse_args()

    sim_df = load_simulations(args.sim_dir)

    ref_path = Path(args.mouthpiece_ref)
    if not ref_path.exists():
        ref_path = Path(__file__).with_name(args.mouthpiece_ref)
    ref_df = pd.read_csv(ref_path)

    sim_df = add_nearest_reference(sim_df, ref_df)

    pairs_df, clusters_df = compute_similarity(sim_df, args.out)

    out = Path(args.out)
    sim_df.to_csv(f"{out}_simulation_runs.csv", index=False, encoding="utf-8-sig")
    pairs_df.to_csv(f"{out}_similarity_pairs.csv", index=False, encoding="utf-8-sig")
    clusters_df.to_csv(f"{out}_clusters.csv", index=False, encoding="utf-8-sig")

    near_cols = ["run_id", "run_name", "instrument", "tip_opening_mm", "nearest_reference", "nearest_reference_tip_mm", "tip_distance_mm", "nearest_reference_source"]
    sim_df[[c for c in near_cols if c in sim_df.columns]].to_csv(f"{out}_nearest_commercial_refs.csv", index=False, encoding="utf-8-sig")

    print("Arquivos gerados:")
    print(f"{out}_simulation_runs.csv")
    print(f"{out}_similarity_pairs.csv")
    print(f"{out}_clusters.csv")
    print(f"{out}_nearest_commercial_refs.csv")


if __name__ == "__main__":
    main()
