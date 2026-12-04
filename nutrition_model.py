
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score, davies_bouldin_score, silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

FEATURES = ["calories", "proteins", "fat", "carbohydrate"]
REQUIRED_COLUMNS = ["name", *FEATURES]
ACTIVITY_FACTORS = {
    "Sedentari (aktivitas sangat ringan)": 1.200,
    "Ringan (olahraga 1–3 hari/minggu)": 1.375,
    "Sedang (olahraga 3–5 hari/minggu)": 1.550,
    "Berat (olahraga 6–7 hari/minggu)": 1.725,
    "Sangat berat (fisik intens + pekerjaan aktif)": 1.900,
}
SEX_OPTIONS = ("Laki-laki", "Perempuan")
UNIT_OPTIONS = ("Belum diketahui", "Per 100 gram", "Per porsi")


@dataclass(frozen=True)
class UserAnalysis:
    bmi: float
    bmi_category: str
    goal: str
    healthy_weight_min_kg: float
    healthy_weight_upper_exclusive_kg: float
    reference_weight_bmi22_kg: float
    estimated_ree_kcal: float
    activity_factor: float
    tdee_kcal: float
    age: int
    sex_for_equation: str
    activity: str


@dataclass
class ClusterResult:
    pipeline: Pipeline
    foods: pd.DataFrame
    metrics: pd.DataFrame
    cluster_profile: pd.DataFrame
    selected_k: int
    auto_k: int
    method: str
    notes: list[str]


def analyze_user(weight_kg: float, height_cm: float, age: int,
                 sex_for_equation: str, activity: str) -> UserAnalysis:
    """BMI untuk skrining usia >=20, REE Mifflin-St Jeor, TDEE estimasi.

    Rumus Mifflin-St Jeor memakai koefisien berdasarkan jenis kelamin biologis
    sebagaimana studi asalnya. Jenis kelamin dan faktor aktivitas adalah input
    untuk suatu estimasi, bukan pengukuran energi individual.
    """
    vals = [weight_kg, height_cm, age]
    if any(not isfinite(float(x)) for x in vals):
        raise ValueError("Berat, tinggi dan usia harus angka yang valid.")
    if int(age) != age or not (20 <= age <= 120):
        raise ValueError("Metode kategori BMI dalam aplikasi ini dibatasi pada usia 20–120 tahun.")
    if not (25 <= weight_kg <= 350):
        raise ValueError("Masukkan berat badan antara 25–350 kg.")
    if not (100 <= height_cm <= 230):
        raise ValueError("Masukkan tinggi badan antara 100–230 cm.")
    if sex_for_equation not in SEX_OPTIONS:
        raise ValueError("Pilihan jenis kelamin untuk persamaan BMR tidak dikenal.")
    if activity not in ACTIVITY_FACTORS:
        raise ValueError("Tingkat aktivitas tidak dikenal.")

    height_m = height_cm / 100
    bmi = weight_kg / (height_m ** 2)
    if bmi < 18.5:
        category, goal = "Berat badan kurang", "kurang"
    elif bmi < 25:
        category, goal = "Berat badan normal", "normal"
    elif bmi < 27:
        category, goal = "Berat badan berlebih", "berlebih"
    else:
        category, goal = "Obesitas", "berlebih"

    sex_constant = 5 if sex_for_equation == "Laki-laki" else -161
    ree = 10 * weight_kg + 6.25 * height_cm - 5 * age + sex_constant
    if ree <= 0:
        raise ValueError("Persamaan menghasilkan estimasi energi tidak valid.")
    factor = ACTIVITY_FACTORS[activity]
    return UserAnalysis(
        bmi=bmi, bmi_category=category, goal=goal,
        healthy_weight_min_kg=18.5 * height_m**2,
        healthy_weight_upper_exclusive_kg=25 * height_m**2,
        reference_weight_bmi22_kg=22 * height_m**2,
        estimated_ree_kcal=ree, activity_factor=factor, tdee_kcal=ree * factor,
        age=int(age), sex_for_equation=sex_for_equation, activity=activity,
    )


def clean_nutrition(df: pd.DataFrame, unit_basis: str = "Belum diketahui") -> tuple[pd.DataFrame, list[str]]:
    """Standarisasi angka; data mustahil untuk basis per-100g dihapus dan dicatat."""
    if unit_basis not in UNIT_OPTIONS:
        raise ValueError(f"Unit basis wajib salah satu dari: {UNIT_OPTIONS}")
    data = df.copy()
    data.columns = data.columns.astype(str).str.strip().str.lower()
    aliases = {"protein": "proteins", "carbs": "carbohydrate", "karbohidrat": "carbohydrate",
               "kalori": "calories", "lemak": "fat", "nama": "name"}
    data = data.rename(columns={x: y for x, y in aliases.items() if x in data.columns and y not in data.columns})
    if data.columns.duplicated().any():
        raise ValueError("Nama kolom duplikat setelah normalisasi. Sesuaikan nama kolom CSV.")
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing_cols:
        raise ValueError("Kolom wajib tidak tersedia: " + ", ".join(missing_cols))
    notes: list[str] = []
    initial = len(data)
    data["name"] = data["name"].astype("string").str.strip()
    data = data.dropna(subset=["name"])
    data = data.loc[data["name"].str.len() > 0].copy()
    if initial != len(data):
        notes.append(f"{initial-len(data)} baris tanpa nama makanan dihapus.")

    for col in FEATURES:
        # Mendukung angka desimal dengan koma selama pemisah CSV tidak bentrok.
        s = data[col].astype("string").str.strip().str.replace(",", ".", regex=False)
        data[col] = pd.to_numeric(s, errors="coerce")
        data[col] = data[col].replace([np.inf, -np.inf], np.nan)

    invalid = data[FEATURES].lt(0).any(axis=1)
    if invalid.any():
        notes.append(f"{int(invalid.sum())} baris bernilai nutrisi negatif dihapus.")
        data = data.loc[~invalid].copy()
    if data.empty:
        raise ValueError("Tidak ada data makanan valid setelah pemeriksaan nilai negatif.")
    for col in FEATURES:
        if not data[col].notna().any():
            raise ValueError(f"Kolom {col} tidak mengandung nilai numerik valid.")
    missing_values = int(data[FEATURES].isna().sum().sum())
    if missing_values:
        data[FEATURES] = data[FEATURES].fillna(data[FEATURES].median())
        notes.append(f"{missing_values} sel nutrisi kosong diimputasi median (perlu dievaluasi).")

    if unit_basis == "Per 100 gram":
        # Nilai per 100g tidak mungkin memuat >100g salah satu makronutrien;
        # data bermasalah tidak digunakan dalam training maupun rekomendasi.
        impossible = data[["proteins", "fat", "carbohydrate"]].gt(100.01).any(axis=1)
        # Tidak batasi kcal <=900 secara keras karena pembulatan / variasi data.
        if impossible.any():
            notes.append(f"{int(impossible.sum())} baris mengandung makronutrien >100 g per 100 g dan dihapus.")
            data = data.loc[~impossible].copy()
    else:
        notes.append("Basis satuan perlu diverifikasi; per porsi yang tidak seragam dapat mengganggu jarak K-Means.")

    before_dedup = len(data)
    data = data.drop_duplicates(subset=REQUIRED_COLUMNS).reset_index(drop=True)
    if len(data) < before_dedup:
        notes.append(f"{before_dedup-len(data)} duplikat identik dihapus.")
    if len(data) < 10:
        raise ValueError("Dataset memerlukan paling sedikit 10 baris makanan valid.")
    if len(data[FEATURES].drop_duplicates()) < 3:
        raise ValueError("Diperlukan minimal tiga pola nutrisi unik untuk memilih K.")
    if unit_basis == "Per 100 gram":
        unreasonable = data["calories"].gt(900)
        if unreasonable.any():
            notes.append(f"PERINGATAN: {int(unreasonable.sum())} nilai energi >900 kkal/100 g; periksa satuan/aslinya.")
    return data, notes


def _silhouette_scaled(x: np.ndarray, labels: np.ndarray) -> tuple[float, int]:
    """Hitung Silhouette Score menggunakan seluruh data, tanpa sampling."""
    n = len(x)
    n_labels = len(np.unique(labels))

    # Validasi syarat sklearn: 2 <= jumlah cluster <= jumlah sampel - 1.
    if n < 3 or n_labels < 2 or n_labels >= n:
        raise ValueError(
            "Silhouette Score memerlukan minimal 2 cluster dan jumlah cluster "
            "lebih kecil dari jumlah data."
        )

    score = silhouette_score(x, labels)
    return float(score), n


def train_food_clusters(df: pd.DataFrame, max_k: int = 10,
                        manual_k: int | None = None,
                        unit_basis: str = "Belum diketahui") -> ClusterResult:
    clean, notes = clean_nutrition(df, unit_basis)
    X = clean[FEATURES].astype(float)
    # log1p mengurangi skew ekstrem; scaler menyamakan sumbangan skala fitur.
    log_values = np.log1p(X.to_numpy(dtype=float))
    scaled = StandardScaler().fit_transform(log_values)
    n_unique = len(pd.DataFrame(scaled).drop_duplicates())
    if int(max_k) != max_k or max_k < 2:
        raise ValueError("max_k harus bilangan bulat minimal 2.")
    upper_k = min(int(max_k), len(clean)-1, n_unique-1)
    if upper_k < 2:
        raise ValueError("Variasi data terlalu kecil untuk evaluasi K >= 2.")

    evaluations = []
    for k in range(2, upper_k+1):
        candidate = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = candidate.fit_predict(scaled)
        actual_labels, counts = np.unique(labels, return_counts=True)
        if len(actual_labels) != k:
            continue
        sil, n_used = _silhouette_scaled(scaled, labels)
        evaluations.append({
            "k": k,
            "silhouette": sil,
            "davies_bouldin": float(davies_bouldin_score(scaled, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(scaled, labels)),
            "inertia": float(candidate.inertia_),
            "min_cluster_size": int(counts.min()),
            "min_cluster_pct": float(100 * counts.min() / len(clean)),
            "silhouette_n_used": n_used,
        })
    if not evaluations:
        raise ValueError("Tidak ada kandidat K yang menghasilkan pengelompokan valid.")
    metrics = pd.DataFrame(evaluations).sort_values("k").reset_index(drop=True)

    # Aturan K optimal operasional (bukan sifat absolut dataset): ambang 2%,
    # diikuti silhouette tertinggi; DBI terendah dan k terkecil sebagai tie-break.
    required_size = max(2, ceil(0.02 * len(clean)))
    eligible = metrics.loc[metrics["min_cluster_size"] >= required_size]
    if eligible.empty:
        eligible = metrics
        notes.append("Tak ada kandidat K dengan setiap cluster >=2% data; ambang ukuran tidak digunakan.")
    auto_k = int(eligible.sort_values(
        ["silhouette", "davies_bouldin", "k"],
        ascending=[False, True, True],
    ).iloc[0]["k"])

    if manual_k is None:
        final_k, method = auto_k, "Otomatis (Silhouette, ukuran cluster, DBI)"
    else:
        if int(manual_k) != manual_k or int(manual_k) not in metrics["k"].tolist():
            raise ValueError(f"K manual tidak valid; pilih dari {metrics['k'].tolist()}.")
        final_k, method = int(manual_k), "Manual (dipilih peneliti)"

    pipe = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=final_k, random_state=42, n_init=20)),
    ])
    clustered = clean.copy()
    clustered["cluster"] = pipe.fit_predict(X).astype(int)
    profile = (
        clustered.groupby("cluster")
        .agg(jumlah_makanan=("name", "size"),
             rata_kalori=("calories", "mean"),
             rata_protein=("proteins", "mean"),
             rata_lemak=("fat", "mean"),
             rata_karbohidrat=("carbohydrate", "mean"))
        .reset_index()
    )
    return ClusterResult(
        pipeline=pipe, foods=clustered, metrics=metrics, cluster_profile=profile,
        selected_k=final_k, auto_k=auto_k, method=method, notes=notes,
    )


def recommend_foods(result: ClusterResult, user: UserAnalysis, top_n: int = 10) -> pd.DataFrame:
    """Peringkat kandidat berdasarkan tujuan BMI, lalu preferensi cluster K-Means.

    Heuristik eksploratif (belum tervalidasi oleh ahli gizi), bukan menu harian.
    TDEE tidak digunakan untuk menebak ukuran porsi tanpa data takaran sajian.
    """
    if top_n < 1:
        raise ValueError("top_n harus positif.")
    foods = result.foods.copy()
    foods = foods.loc[(foods["calories"] > 0) & foods["name"].notna()].copy()
    if foods.empty:
        return foods
    percentiles = foods[FEATURES].rank(pct=True, method="average")
    if user.goal == "kurang":
        individual_score = (0.45 * percentiles["calories"]
                            + 0.40 * percentiles["proteins"]
                            + 0.15 * percentiles["carbohydrate"])
        qualified = foods["proteins"] >= foods["proteins"].quantile(0.20)
        rationale = "Energi dan protein relatif lebih tinggi"
    elif user.goal == "berlebih":
        individual_score = (0.40 * (1 - percentiles["calories"])
                            + 0.45 * percentiles["proteins"]
                            + 0.15 * (1 - percentiles["fat"]))
        qualified = foods["proteins"] >= foods["proteins"].quantile(0.20)
        rationale = "Energi relatif lebih rendah dengan protein"
    else:
        mid_energy = (1 - 2 * (percentiles["calories"] - 0.5).abs()).clip(0, 1)
        individual_score = (0.35 * mid_energy
                            + 0.45 * percentiles["proteins"]
                            + 0.20 * (1 - percentiles["fat"]))
        qualified = pd.Series(True, index=foods.index)
        rationale = "Energi relatif moderat dan sumber protein"

    foods["skor_individu"] = individual_score.clip(0, 1)
    cluster_scores = foods.groupby("cluster")["skor_individu"].mean()
    foods["skor_cluster"] = foods["cluster"].map(cluster_scores)
    foods["skor_heuristik"] = (0.65 * foods["skor_individu"]
                              + 0.35 * foods["skor_cluster"]).clip(0, 1)
    selected_clusters = cluster_scores.sort_values(ascending=False).index[:max(1, ceil(result.selected_k / 3))]
    foods["cluster_prioritas"] = foods["cluster"].isin(selected_clusters)
    foods["alasan_umum"] = rationale
    foods = foods.loc[qualified].copy()
    # Preferensi cluster didahulukan, sisanya mengisi jika kandidat tidak cukup.
    foods = foods.sort_values(["cluster_prioritas", "skor_heuristik", "name"],
                              ascending=[False, False, True])
    return foods.drop_duplicates(subset=["name"], keep="first").head(top_n).reset_index(drop=True)
