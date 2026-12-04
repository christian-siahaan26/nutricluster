from __future__ import annotations

import base64
import html
import io
import json
import re
import textwrap
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

import joblib
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from nutrition_model import (
    ACTIVITY_FACTORS,
    FEATURES,
    SEX_OPTIONS,
    ClusterResult,
    analyze_user,
    recommend_foods,
)


APP_DIR = Path(__file__).resolve().parent
EXPECTED_K = 3
DEFAULT_ARTIFACT_DIR = APP_DIR / "artifacts" / "k3"

REQUIRED_ARTIFACTS = (
    "kmeans_pipeline.joblib",
    "foods_clustered.csv",
    "evaluation.csv",
    "cluster_profile.csv",
    "metadata.json",
)

PAGE_PROFILE = "Sistem Rekomendasi Makanan"
PAGE_NUTRIENT = "Rekomendasi Berdasarkan Nutrisi"
PAGE_OPTIONS = [PAGE_PROFILE, PAGE_NUTRIENT]


st.set_page_config(
    page_title="NutriCluster | Rekomendasi Makanan",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Main content expands to the available laptop/browser width when sidebar collapses. */
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {
        width: 100% !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
    }
    [data-testid="stMainBlockContainer"] {
        padding-left: clamp(1rem, 2.2vw, 2.5rem) !important;
        padding-right: clamp(1rem, 2.2vw, 2.5rem) !important;
    }
    .main .block-container {
        width: 100% !important;
        max-width: 100% !important;
    }

    /* Ringkasan BMI/BMR/TDEE: 4 kolom desktop, 2 kolom tablet dan HP. */
    .metric-summary-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        width: 100%;
        margin: 0.5rem 0 1rem;
    }
    .metric-summary-card {
        min-width: 0;
        padding: 0.9rem 1rem;
        border: 1px solid rgba(120, 130, 125, .24);
        border-radius: 12px;
        background: var(--secondary-background-color);
        box-sizing: border-box;
    }
    .metric-summary-label {
        color: var(--secondary-text-color);
        font-size: 0.88rem;
        line-height: 1.3;
        margin-bottom: 0.45rem;
        overflow-wrap: anywhere;
    }
    .metric-summary-value {
        color: var(--text-color);
        font-size: clamp(1.05rem, 1.45vw, 1.45rem);
        line-height: 1.25;
        font-weight: 700;
        white-space: normal;
        overflow-wrap: anywhere;
        word-break: normal;
    }

    @media (min-width: 641px) and (max-width: 1024px) {
        .metric-summary-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.75rem;
        }
        .metric-summary-value {
            font-size: clamp(1.15rem, 2.2vw, 1.45rem);
        }
    }

    @media (max-width: 640px) {
        .metric-summary-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.55rem;
        }
        .metric-summary-card {
            padding: 0.7rem 0.75rem;
        }
        .metric-summary-label {
            font-size: 0.78rem;
        }
        .metric-summary-value {
            font-size: clamp(0.95rem, 4vw, 1.15rem);
        }
        /* Judul halaman lebih proporsional pada layar HP. */
        .stApp h1,
        [data-testid="stHeading"] h1 {
            font-size: clamp(1.35rem, 5.5vw, 1.8rem) !important;
            line-height: 1.2 !important;
            letter-spacing: -0.02em;
        }
    }

    /* Sidebar: dark green, readable navigation, and visible collapse controls. */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div:first-child,
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        background: #173f34 !important;
        /* Jangan paksa min/max width: biarkan panah native Streamlit
           mengatur lebar sidebar dan membebaskan ruang saat collapse. */
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.2rem;
    }
    /* Saat collapsed, jangan sisakan ruang layout untuk panel sidebar. */
    [data-testid="stSidebar"][aria-expanded="false"] {
        min-width: 0 !important;
        max-width: 0 !important;
        width: 0 !important;
    }
    [data-testid="stSidebar"] *,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span {
        color: #f3f8f5 !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #d5e6dd !important;
    }
    [data-testid="stSidebar"] .stRadio label {
        border-radius: 10px;
        padding: 8px 10px;
        margin: 3px 0;
        transition: background .15s ease;
    }
    [data-testid="stSidebar"] .stRadio label:hover {
        background: #245748 !important;
    }
    [data-testid="stSidebar"] .stButton > button {
        color: #ffffff !important;
        background: #245748 !important;
        border: 1px solid #477b68 !important;
        border-radius: 10px !important;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: #2d6a55 !important;
        border-color: #8ab9a2 !important;
    }

    /* Streamlit's native arrow controls sidebar collapse/expand. */
    /* Do not override its display, position, or click behavior. */

    /* Responsive food-card grid:
       mobile <= 640px: 1 card/row (preserves the current mobile layout)
       tablet 641-1024px: 2 cards/row
       laptop/desktop >= 1025px: 4 cards/row
    */
    .food-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 1rem;
        align-items: stretch;
        width: 100%;
    }
    .food-card-link {
        display: block;
        min-width: 0;
        height: 100%;
        color: inherit !important;
        text-decoration: none !important;
        margin-bottom: 0;
    }
    @media (min-width: 641px) and (max-width: 1024px) {
        .food-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: .9rem;
        }
    }
    @media (max-width: 640px) {
        .food-grid {
            grid-template-columns: minmax(0, 1fr);
            gap: .85rem;
        }
    }
    .food-card {
        overflow: hidden;
        height: 100%;
        min-height: 355px;
        border: 1px solid rgba(120, 130, 125, .24);
        border-radius: 16px;
        background: var(--secondary-background-color);
        transition: transform .16s ease, box-shadow .16s ease, border-color .16s ease;
    }
    .food-card:hover {
        transform: translateY(-3px);
        border-color: #26966d;
        box-shadow: 0 8px 24px rgba(0, 0, 0, .10);
    }
    .food-card-image {
        position: relative;
        width: 100%;
        height: 175px;
        overflow: hidden;
        background: #edf2ef;
    }
    .food-card-image img {
        display: block;
        width: 100%;
        height: 175px;
        object-fit: cover;
    }
    .food-card-placeholder {
        width: 100%;
        height: 175px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 7px;
        color: #527464;
        background: linear-gradient(135deg, #edf4ef, #dce9e1);
        font-size: 42px;
    }
    .food-card-placeholder small,
    .detail-image-placeholder small {
        color: #527464;
        font-size: 12px;
        font-weight: 600;
    }
    .food-card-body {
        padding: 14px 15px 13px;
    }
    .food-card-title {
        font-size: 1.02rem;
        line-height: 1.35;
        font-weight: 700;
        min-height: 2.7em;
        margin-bottom: 5px;
        color: var(--text-color);
    }
    .food-card-energy {
        color: #16845d;
        font-weight: 700;
        font-size: .94rem;
        margin-bottom: 11px;
    }
    .food-card-nutrients {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 7px;
    }
    .food-nutrient {
        border-radius: 9px;
        padding: 7px 8px;
        background: rgba(125, 135, 130, .10);
        font-size: .78rem;
        color: var(--text-color);
    }
    .food-nutrient strong {
        display: block;
        font-size: .88rem;
        margin-top: 2px;
    }
    .food-card-cta {
        margin-top: 12px;
        color: #16845d;
        font-weight: 650;
        font-size: .82rem;
    }
    .detail-image {
        display: block;
        width: 100%;
        max-height: 440px;
        object-fit: cover;
        border-radius: 16px;
        border: 1px solid rgba(120, 130, 125, .20);
    }
    .detail-image-placeholder {
        min-height: 300px;
        border-radius: 16px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 12px;
        background: linear-gradient(135deg, #edf4ef, #dce9e1);
        font-size: 72px;
    }
    @media (max-width: 700px) {
        .food-card { min-height: 330px; }
        .food-card-image, .food-card-image img, .food-card-placeholder {
            height: 145px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model K-Means...")
def _load_pipeline(model_path: str, modified_ns: int):
    """Muat model lokal; modified_ns menjadi bagian cache key."""
    del modified_ns
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def _load_csv(csv_path: str, modified_ns: int) -> pd.DataFrame:
    del modified_ns
    return pd.read_csv(csv_path, encoding="utf-8-sig")


@st.cache_data(show_spinner=False)
def _load_json(json_path: str, modified_ns: int) -> dict[str, Any]:
    del modified_ns
    with open(json_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_artifact_dir() -> Path:
    """Website selalu memakai artefak model final K=3."""
    return DEFAULT_ARTIFACT_DIR


def load_trained_result(folder: Path) -> tuple[ClusterResult, dict[str, Any]]:
    """Muat pipeline dan hasil training tanpa menjalankan fit/train."""
    missing = [name for name in REQUIRED_ARTIFACTS if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Artefak model belum lengkap di '{folder}'. File yang belum ada: "
            + ", ".join(missing)
        )

    model_file = folder / "kmeans_pipeline.joblib"
    foods_file = folder / "foods_clustered.csv"
    metrics_file = folder / "evaluation.csv"
    profile_file = folder / "cluster_profile.csv"
    metadata_file = folder / "metadata.json"

    pipeline = _load_pipeline(str(model_file), model_file.stat().st_mtime_ns)
    foods = _load_csv(str(foods_file), foods_file.stat().st_mtime_ns)
    metrics = _load_csv(str(metrics_file), metrics_file.stat().st_mtime_ns)
    profile = _load_csv(str(profile_file), profile_file.stat().st_mtime_ns)
    metadata = _load_json(str(metadata_file), metadata_file.stat().st_mtime_ns)

    required_food_columns = {"name", "cluster", *FEATURES}
    missing_food_columns = sorted(required_food_columns.difference(foods.columns))
    if missing_food_columns:
        raise ValueError(
            "foods_clustered.csv tidak memiliki kolom wajib: "
            + ", ".join(missing_food_columns)
        )
    if foods.empty:
        raise ValueError("foods_clustered.csv tidak berisi data makanan.")

    try:
        model_k = int(pipeline.named_steps["kmeans"].n_clusters)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Pipeline tidak memiliki langkah K-Means bernama 'kmeans'. "
            "Gunakan artefak dari train_model.py versi proyek ini."
        ) from exc

    selected_k = int(metadata.get("k_selected", model_k))
    auto_k = int(metadata.get("k_auto", selected_k))
    if model_k != selected_k:
        raise ValueError(
            f"K tidak konsisten: metadata menyebut K={selected_k}, "
            f"sedangkan pipeline menyimpan K={model_k}. Latih ulang artefak."
        )
    if model_k != EXPECTED_K:
        raise ValueError(
            f"Website dikunci untuk model K={EXPECTED_K}, tetapi artefak yang "
            f"ditemukan menggunakan K={model_k}. Siapkan artefak final K=3 "
            f"di folder artifacts/k3."
        )

    foods["cluster"] = pd.to_numeric(foods["cluster"], errors="raise").astype(int)
    for feature in FEATURES:
        foods[feature] = pd.to_numeric(foods[feature], errors="raise")
    foods["name"] = foods["name"].astype("string").str.strip()

    # ID dipakai untuk membuka detail makanan melalui tautan kartu.
    if "id" not in foods.columns:
        foods["id"] = foods.index.astype(str)
    foods["_food_key"] = foods["id"].astype("string")
    missing_keys = foods["_food_key"].isna() | foods["_food_key"].str.strip().eq("")
    if missing_keys.any():
        foods.loc[missing_keys, "_food_key"] = [
            f"row-{idx}" for idx in foods.index[missing_keys]
        ]

    result = ClusterResult(
        pipeline=pipeline,
        foods=foods,
        metrics=metrics,
        cluster_profile=profile,
        selected_k=selected_k,
        auto_k=auto_k,
        method=str(metadata.get("method", "Model tersimpan")),
        notes=list(metadata.get("notes", [])),
    )
    return result, metadata


def _make_recommendation_result(result: ClusterResult) -> tuple[ClusterResult, pd.DataFrame]:
    """Keluarkan minyak/lemak murni dari kandidat rekomendasi makanan utama.

    Minyak tetap ada pada hasil training K-Means. Filter ini hanya diterapkan
    pada daftar yang disajikan sebagai makanan, bukan bahan minyak/lemak murni.
    """
    names = result.foods["name"].fillna("").astype(str)
    oil_mask = names.str.contains(
        r"\bminyak\b|\blemak babi\b", case=False, regex=True
    )
    oil_items = result.foods.loc[oil_mask].copy()
    candidate_foods = result.foods.loc[~oil_mask].copy()

    recommendation_result = ClusterResult(
        pipeline=result.pipeline,
        foods=candidate_foods,
        metrics=result.metrics,
        cluster_profile=result.cluster_profile,
        selected_k=result.selected_k,
        auto_k=result.auto_k,
        method=result.method,
        notes=result.notes,
    )
    return recommendation_result, oil_items


def _valid_image_url(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    url = str(value).strip()
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return url


def _food_image_url(row: pd.Series) -> str | None:
    """Ambil URL gambar dari kolom image/image_url/gambar jika tersedia."""
    for column in ("image", "image_url", "gambar"):
        if column in row.index:
            url = _valid_image_url(row.get(column))
            if url:
                return url
    return None


@st.cache_data(ttl=86400, max_entries=300, show_spinner=False)
def _fetch_food_image_data_uri(url: str) -> str | None:
    """Unduh, validasi, dan optimalkan gambar; URL rusak menghasilkan placeholder.

    Cache 24 jam mencegah URL yang sama diminta berulang kali. Gambar dikonversi
    menjadi JPEG kecil agar kartu tidak bergantung pada hotlink browser eksternal.
    """
    request = Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
            ),
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
            "Referer": "https://www.google.com/",
        },
    )

    try:
        with urlopen(request, timeout=4) as response:
            raw = response.read(5 * 1024 * 1024 + 1)

        # Hindari file terlalu besar atau respons HTML yang menyamar sebagai gambar.
        if not raw or len(raw) > 5 * 1024 * 1024:
            return None

        with Image.open(io.BytesIO(raw)) as source:
            if getattr(source, "is_animated", False):
                source.seek(0)
            image = ImageOps.exif_transpose(source)
            image.load()
            image = image.convert("RGB")
            image.thumbnail((900, 900))

            output = io.BytesIO()
            image.save(output, format="JPEG", quality=82, optimize=True)

        encoded = base64.b64encode(output.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    except (
        OSError,
        TimeoutError,
        ValueError,
        UnidentifiedImageError,
    ):
        return None
    except Exception:
        # Termasuk HTTPError/URLError, URL kedaluwarsa, dan server gambar menolak akses.
        return None


def _food_image_data_uri(row: pd.Series) -> str | None:
    url = _food_image_url(row)
    if not url:
        return None
    return _fetch_food_image_data_uri(url)


def _number(row: pd.Series, key: str) -> float:
    try:
        value = float(row.get(key, 0))
        return value if pd.notna(value) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _food_card_html(row: pd.Series, source_page: str) -> str:
    """Bangun markup satu kartu makanan yang dapat diklik untuk membuka detail."""
    food_key = str(row.get("_food_key", row.get("id", row.get("name", ""))))
    query = urlencode({"food_id": food_key, "from": source_page})
    href = html.escape(f"?{query}", quote=True)

    name = str(row.get("name", "Makanan"))
    safe_name = html.escape(name)
    image_data_uri = _food_image_data_uri(row)

    if image_data_uri:
        image_markup = (
            '<div class="food-card-image">'
            f'<img src="{image_data_uri}" alt="" loading="lazy">'
            '</div>'
        )
    else:
        image_markup = (
            '<div class="food-card-image">'
            '<div class="food-card-placeholder">'
            '<span>🥗</span><small>Gambar belum tersedia</small>'
            '</div></div>'
        )

    calories = _number(row, "calories")
    protein = _number(row, "proteins")
    fat = _number(row, "fat")
    carbs = _number(row, "carbohydrate")

    return textwrap.dedent(f"""
        <a class="food-card-link" href="{href}" target="_self"
           aria-label="Lihat detail {safe_name}">
          <div class="food-card">
            {image_markup}
            <div class="food-card-body">
              <div class="food-card-title">{safe_name}</div>
              <div class="food-card-energy">{calories:,.0f} kkal / 100 g</div>
              <div class="food-card-nutrients">
                <div class="food-nutrient">Protein<strong>{protein:g} g</strong></div>
                <div class="food-nutrient">Lemak<strong>{fat:g} g</strong></div>
                <div class="food-nutrient">Karbohidrat<strong>{carbs:g} g</strong></div>
                <div class="food-nutrient">Energi<strong>{calories:,.0f} kkal</strong></div>
              </div>
              <div class="food-card-cta">Lihat detail makanan →</div>
            </div>
          </div>
        </a>
    """).strip()


def _render_food_grid(foods: pd.DataFrame, source_page: str, columns_per_row: int = 4) -> None:
    """Render kartu dalam CSS grid yang responsif sesuai ukuran perangkat."""
    if foods.empty:
        st.info("Tidak ada makanan yang cocok dengan kriteria saat ini.")
        return

    # Tablet dan mobile diatur oleh media query CSS.
    cards_html = "\n".join(
        _food_card_html(row, source_page)
        for _, row in foods.iterrows()
    )
    grid_html = (
        '<div class="food-grid">'
        + cards_html
        + '</div>'
    )
    st.markdown(grid_html, unsafe_allow_html=True)


def _render_food_detail(food: pd.Series, source_page: str) -> None:
    if st.button("← Kembali ke hasil rekomendasi"):
        st.query_params.clear()
        st.rerun()

    st.title(str(food.get("name", "Detail makanan")))
    st.caption("Informasi kandungan nutrisi berdasarkan dataset per 100 gram makanan.")

    left, right = st.columns([1.05, 1.35], gap="large")
    with left:
        image_data_uri = _food_image_data_uri(food)
        if image_data_uri:
            st.markdown(
                f'<img class="detail-image" src="{image_data_uri}" alt="">',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="detail-image-placeholder">'
                '<span>🥗</span><small>Gambar belum tersedia</small>'
                '</div>',
                unsafe_allow_html=True,
            )

    calories = _number(food, "calories")
    protein = _number(food, "proteins")
    fat = _number(food, "fat")
    carbs = _number(food, "carbohydrate")

    with right:
        st.subheader("Kandungan nutrisi")
        m1, m2 = st.columns(2)
        m1.metric("Energi", f"{calories:,.0f} kkal")
        m2.metric("Protein", f"{protein:g} g")
        m3, m4 = st.columns(2)
        m3.metric("Lemak", f"{fat:g} g")
        m4.metric("Karbohidrat", f"{carbs:g} g")
        st.caption("Seluruh angka di atas merupakan kandungan dalam 100 gram makanan.")
        st.info(
            "Nilai nutrisi dapat berbeda menurut bahan, resep, merek, dan cara pengolahan. "
            "Dataset ini tidak menyediakan informasi lengkap seperti natrium, serat, gula, "
            "alergen, atau ukuran porsi aktual."
        )

    st.divider()
    st.subheader("Estimasi kandungan berdasarkan berat")
    grams = st.slider(
        "Berat makanan (gram)",
        min_value=25,
        max_value=500,
        value=100,
        step=25,
        key=f"detail_grams_{food.get('_food_key', food.get('name', 'food'))}",
    )
    ratio = grams / 100
    estimate_cols = st.columns(4)
    estimate_cols[0].metric("Energi", f"{calories * ratio:,.0f} kkal")
    estimate_cols[1].metric("Protein", f"{protein * ratio:.1f} g")
    estimate_cols[2].metric("Lemak", f"{fat * ratio:.1f} g")
    estimate_cols[3].metric("Karbohidrat", f"{carbs * ratio:.1f} g")


def _show_artifact_error(folder: Path, error: Exception) -> None:
    st.error("Model hasil training belum dapat dimuat.")
    st.code(str(error))
    st.markdown(
        """Pastikan artefak model K=3 tersedia di folder `artifacts/k3`.

Jika belum tersedia, jalankan training final dari folder proyek:

```bash
python train_model.py --csv nutrition.csv --basis per100g --max-k 10 --k 3 --out artifacts/k3
```

Kemudian jalankan kembali:

```bash
streamlit run app.py
```"""
    )
    st.caption(f"Folder artefak yang dicari: `{folder}`")


def _render_profile_page(result: ClusterResult) -> None:
    st.title("🥗 Sistem Rekomendasi Makanan")
    st.write(
        "Masukkan profil tubuh untuk melihat kategori BMI, estimasi kebutuhan energi, "
        "dan rekomendasi makanan berdasarkan karakteristik nutrisi."
    )

    saved_inputs = st.session_state.get("profile_saved_inputs", {})
    defaults = {
        "weight": float(saved_inputs.get("weight", 65.0)),
        "height": float(saved_inputs.get("height", 165.0)),
        "age": int(saved_inputs.get("age", 25)),
        "sex": saved_inputs.get("sex", SEX_OPTIONS[0]),
        "activity": saved_inputs.get("activity", list(ACTIVITY_FACTORS)[0]),
        "count": int(saved_inputs.get("count", 9)),
    }

    with st.form("user_profile_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            weight = st.number_input(
                "Berat badan (kg)", min_value=25.0, max_value=350.0,
                value=defaults["weight"], step=0.5, key="profile_weight_input",
            )
            height = st.number_input(
                "Tinggi badan (cm)", min_value=100.0, max_value=230.0,
                value=defaults["height"], step=0.5, key="profile_height_input",
            )
        with col2:
            age = st.number_input(
                "Usia (tahun)", min_value=20, max_value=120,
                value=defaults["age"], step=1, key="profile_age_input",
            )
            sex = st.selectbox(
                "Jenis kelamin untuk persamaan estimasi energi",
                SEX_OPTIONS,
                index=SEX_OPTIONS.index(defaults["sex"]) if defaults["sex"] in SEX_OPTIONS else 0,
                key="profile_sex_input",
                help=(
                    "Persamaan Mifflin–St Jeor menggunakan koefisien laki-laki/perempuan. "
                    "Hasilnya merupakan estimasi, bukan pengukuran metabolisme langsung."
                ),
            )
        with col3:
            activity_options = list(ACTIVITY_FACTORS)
            activity = st.selectbox(
                "Tingkat aktivitas",
                activity_options,
                index=activity_options.index(defaults["activity"])
                if defaults["activity"] in activity_options else 0,
                key="profile_activity_input",
            )
            count = st.slider(
                "Jumlah rekomendasi makanan", 3, 18, defaults["count"],
                key="profile_count_input",
            )
        submitted = st.form_submit_button(
            "Analisis profil dan tampilkan rekomendasi",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        current_inputs = {
            "weight": float(weight),
            "height": float(height),
            "age": int(age),
            "sex": sex,
            "activity": activity,
            "count": int(count),
        }
        try:
            current_user = analyze_user(
                current_inputs["weight"],
                current_inputs["height"],
                current_inputs["age"],
                current_inputs["sex"],
                current_inputs["activity"],
            )
            current_recs = recommend_foods(
                result, current_user, top_n=current_inputs["count"]
            )
        except ValueError as exc:
            st.error(str(exc))
            return

        st.session_state["profile_saved_inputs"] = current_inputs
        st.session_state["profile_saved_recs"] = current_recs.copy()
        st.session_state["profile_has_results"] = True

    if not st.session_state.get("profile_has_results", False):
        st.info(
            "Isi profil pengguna lalu tekan tombol analisis untuk melihat BMI, "
            "kebutuhan energi, dan rekomendasi makanan."
        )
        return

    current_inputs = st.session_state["profile_saved_inputs"]
    try:
        user = analyze_user(
            current_inputs["weight"],
            current_inputs["height"],
            current_inputs["age"],
            current_inputs["sex"],
            current_inputs["activity"],
        )
    except (KeyError, ValueError) as exc:
        st.error(f"Profil tersimpan tidak dapat dihitung: {exc}")
        return

    recs = st.session_state.get("profile_saved_recs")
    if not isinstance(recs, pd.DataFrame):
        recs = recommend_foods(
            result, user, top_n=int(current_inputs["count"])
        )
        st.session_state["profile_saved_recs"] = recs.copy()

    weight = float(current_inputs["weight"])
    height = float(current_inputs["height"])
    age = int(current_inputs["age"])
    sex = current_inputs["sex"]

    st.divider()
    st.subheader("Hasil analisis profil tubuh")
    metric_cards_html = f"""
    <div class="metric-summary-grid">
      <div class="metric-summary-card">
        <div class="metric-summary-label">BMI / IMT</div>
        <div class="metric-summary-value">{user.bmi:.2f} kg/m²</div>
      </div>
      <div class="metric-summary-card">
        <div class="metric-summary-label">Estimasi BMR / REE</div>
        <div class="metric-summary-value">{user.estimated_ree_kcal:,.0f} kkal/hari</div>
      </div>
      <div class="metric-summary-card">
        <div class="metric-summary-label">Faktor aktivitas</div>
        <div class="metric-summary-value">{user.activity_factor:.3f}×</div>
      </div>
      <div class="metric-summary-card">
        <div class="metric-summary-label">Estimasi kebutuhan energi (TDEE)</div>
        <div class="metric-summary-value">{user.tdee_kcal:,.0f} kkal/hari</div>
      </div>
    </div>
    """
    st.markdown(metric_cards_html, unsafe_allow_html=True)

    category_col, range_col = st.columns([1, 2])
    with category_col:
        st.markdown("**Kategori BMI**")
        st.subheader(user.bmi_category)
    with range_col:
        st.markdown("**Rentang berat badan pada BMI normal**")
        st.write(
            f"{user.healthy_weight_min_kg:.1f} kg sampai kurang dari "
            f"{user.healthy_weight_upper_exclusive_kg:.1f} kg pada tinggi {height:.1f} cm."
        )
        st.caption(
            f"Berat yang setara dengan BMI 22: {user.reference_weight_bmi22_kg:.1f} kg. "
            "Ini hanya titik referensi matematis, bukan target wajib."
        )

    with st.expander("Lihat rumus perhitungan"):
        st.markdown("**BMI / IMT**")
        st.latex(r"BMI = \frac{BB\,(kg)}{TB\,(m)^2}")
        st.code(f"BMI = {weight:g} / ({height:g}/100)^2 = {user.bmi:.2f}")
        st.markdown("**Estimasi BMR / REE – Mifflin–St Jeor**")
        constant = "+ 5" if sex == "Laki-laki" else "- 161"
        st.code(
            f"REE = 10×{weight:g} + 6.25×{height:g} - 5×{age} {constant} "
            f"= {user.estimated_ree_kcal:.2f} kkal/hari"
        )
        st.markdown("**Estimasi kebutuhan energi harian**")
        st.code(
            f"TDEE = {user.estimated_ree_kcal:.2f} × {user.activity_factor:.3f} "
            f"= {user.tdee_kcal:.2f} kkal/hari"
        )

    st.info(
        "TDEE adalah estimasi energi untuk mempertahankan berat badan saat ini, bukan otomatis "
        "target kalori untuk menaikkan atau menurunkan berat badan. BMI merupakan alat skrining, "
        "bukan diagnosis medis. Aplikasi ini ditujukan sebagai prototipe edukasi untuk orang dewasa."
    )

    st.divider()
    st.subheader("Rekomendasi makanan")
    if recs.empty:
        st.warning("Tidak ditemukan kandidat makanan yang memenuhi aturan pemeringkatan.")
        return

    st.caption(
        "Pilih atau klik kartu makanan untuk melihat detail kandungan nutrisinya. "
        "Nilai pada kartu menggunakan basis per 100 gram."
    )
    _render_food_grid(recs, "profile", columns_per_row=4)

    download_columns = ["name", *FEATURES]
    available_columns = [column for column in download_columns if column in recs.columns]
    st.download_button(
        "Unduh daftar rekomendasi (.csv)",
        data=recs[available_columns].to_csv(index=False).encode("utf-8-sig"),
        file_name="rekomendasi_nutricluster.csv",
        mime="text/csv",
        key="download_profile_recommendations",
    )

    st.caption(
        "Pemeringkatan menggunakan kategori BMI dan profil nutrisi makanan hasil clustering. "
        "Rekomendasi ini bersifat eksploratif, bukan menu klinis atau pengganti konsultasi ahli gizi."
    )


def _render_nutrient_page(result: ClusterResult) -> None:
    st.title("🔎 Rekomendasi Berdasarkan Nutrisi")
    st.write(
        "Cari makanan berdasarkan kandungan nutrisi per 100 gram. "
        "Contohnya, makanan dengan protein tinggi atau karbohidrat rendah."
    )

    saved_filters = st.session_state.get("nutrient_saved_filters", {})
    filter_options = [
        "Protein tinggi",
        "Karbohidrat rendah",
        "Karbohidrat tinggi",
        "Lemak rendah",
        "Lemak tinggi",
        "Kalori rendah",
        "Kalori tinggi",
        "Semua makanan",
    ]
    strictness_options = [
        "Longgar — 50% teratas/terbawah",
        "Sedang — 25% teratas/terbawah",
        "Ketat — 10% teratas/terbawah",
    ]
    display_options = [6, 9, 12, 18, 24, 36]

    saved_filter = saved_filters.get("filter_label", "Protein tinggi")
    saved_strictness = saved_filters.get(
        "strictness_label", "Sedang — 25% teratas/terbawah"
    )
    saved_count = int(saved_filters.get("display_count", 12))
    saved_search = saved_filters.get("search_name", "")

    controls1, controls2 = st.columns([1.2, 1])
    with controls1:
        filter_label = st.selectbox(
            "Pilih kriteria nutrisi",
            filter_options,
            index=filter_options.index(saved_filter) if saved_filter in filter_options else 0,
            key="nutrient_filter_widget",
        )
    with controls2:
        strictness_label = st.selectbox(
            "Ketatnya filter",
            strictness_options,
            index=strictness_options.index(saved_strictness)
            if saved_strictness in strictness_options else 1,
            key="nutrient_strictness_widget",
            help=(
                "Filter menggunakan persentil dari dataset. Misalnya, protein tinggi "
                "dengan tingkat sedang menampilkan sekitar 25% makanan dengan protein tertinggi."
            ),
        )

    search_col, count_col = st.columns([2, 1])
    with search_col:
        search_name = st.text_input(
            "Cari nama makanan (opsional)",
            value=saved_search,
            placeholder="Contoh: ikan, ayam, tempe...",
            key="nutrient_search_widget",
        )
    with count_col:
        display_count = st.selectbox(
            "Jumlah kartu",
            display_options,
            index=display_options.index(saved_count) if saved_count in display_options else 2,
            key="nutrient_display_count_widget",
        )

    # Mirror current values into non-widget keys; these survive a detail-page rerun.
    st.session_state["nutrient_saved_filters"] = {
        "filter_label": filter_label,
        "strictness_label": strictness_label,
        "search_name": search_name,
        "display_count": int(display_count),
    }

    foods = result.foods.copy()
    foods = foods.loc[
        foods["name"].notna()
        & foods["calories"].gt(0)
    ].copy()

    # Bahan minyak/lemak murni tidak ditampilkan sebagai rekomendasi makanan utama.
    names = foods["name"].fillna("").astype(str)
    foods = foods.loc[
        ~names.str.contains(r"\bminyak\b|\blemak babi\b", case=False, regex=True)
    ].copy()

    filter_map = {
        "Protein tinggi": ("proteins", "high", "protein"),
        "Karbohidrat rendah": ("carbohydrate", "low", "karbohidrat"),
        "Karbohidrat tinggi": ("carbohydrate", "high", "karbohidrat"),
        "Lemak rendah": ("fat", "low", "lemak"),
        "Lemak tinggi": ("fat", "high", "lemak"),
        "Kalori rendah": ("calories", "low", "kalori"),
        "Kalori tinggi": ("calories", "high", "kalori"),
    }

    threshold_message = "Menampilkan seluruh makanan yang tersedia."
    if filter_label != "Semua makanan" and not foods.empty:
        feature, direction, nutrient_name = filter_map[filter_label]
        tail_fraction = {
            "Longgar — 50% teratas/terbawah": 0.50,
            "Sedang — 25% teratas/terbawah": 0.25,
            "Ketat — 10% teratas/terbawah": 0.10,
        }[strictness_label]
        quantile = 1 - tail_fraction if direction == "high" else tail_fraction
        threshold = float(foods[feature].quantile(quantile))

        if direction == "high":
            foods = foods.loc[foods[feature] >= threshold].copy()
            foods = foods.sort_values([feature, "name"], ascending=[False, True])
            operator = "≥"
        else:
            foods = foods.loc[foods[feature] <= threshold].copy()
            foods = foods.sort_values([feature, "name"], ascending=[True, True])
            operator = "≤"

        unit = "kkal/100 g" if feature == "calories" else "g/100 g"
        threshold_message = (
            f"Ambang {nutrient_name}: {operator} {threshold:.2f} {unit}. "
            f"Filter menampilkan sekitar {int(tail_fraction * 100)}% data "
            f"pada sisi distribusi yang dipilih."
        )
    else:
        foods = foods.sort_values("name", ascending=True)

    if search_name.strip():
        foods = foods.loc[
            foods["name"].astype(str).str.contains(
                re.escape(search_name.strip()), case=False, na=False
            )
        ].copy()

    st.info(threshold_message)
    st.write(f"**{len(foods):,} makanan ditemukan.**")

    foods = foods.head(int(display_count))
    if foods.empty:
        st.warning("Tidak ada makanan yang sesuai. Coba ubah kriteria atau kata pencarian.")
        return

    st.caption(
        "Klik gambar atau bagian kartu makanan untuk membuka detail. "
        "Seluruh angka nutrisi menggunakan basis per 100 gram."
    )
    _render_food_grid(foods, "nutrisi", columns_per_row=4)

    available_columns = ["name", *FEATURES]
    st.download_button(
        "Unduh hasil filter (.csv)",
        data=foods[available_columns].to_csv(index=False).encode("utf-8-sig"),
        file_name="hasil_filter_nutrisi.csv",
        mime="text/csv",
    )


# -------------------
# Memuat model final
# -------------------
ARTIFACT_DIR = _resolve_artifact_dir()
try:
    trained_result, model_metadata = load_trained_result(ARTIFACT_DIR)
    model_load_error: Exception | None = None
except Exception as exc:
    trained_result = None
    model_metadata = {}
    model_load_error = exc

st.sidebar.title("🥗 NutriCluster")
st.sidebar.caption("Pilih layanan")

page_from_query = str(st.query_params.get("from", "profile"))
food_id_from_query = st.query_params.get("food_id")

detail_source_page = (
    PAGE_NUTRIENT if page_from_query == "nutrisi" else PAGE_PROFILE
)

if food_id_from_query:
    detail_route_key = str(food_id_from_query)
    if st.session_state.get("_nutricluster_detail_route_key") != detail_route_key:
        st.session_state["main_navigation"] = detail_source_page
        st.session_state["_nutricluster_detail_route_key"] = detail_route_key
else:
    st.session_state.pop("_nutricluster_detail_route_key", None)

selected_page = st.sidebar.radio(
    "Menu utama",
    PAGE_OPTIONS,
    key="main_navigation",
    label_visibility="collapsed",
)

if food_id_from_query and selected_page != detail_source_page:
    st.query_params.clear()
    st.session_state.pop("_nutricluster_detail_route_key", None)
    st.rerun()

if trained_result is None:
    st.title("🥗 NutriCluster")
    _show_artifact_error(ARTIFACT_DIR, model_load_error or RuntimeError("Artefak tidak ditemukan."))
    st.stop()

basis = str(model_metadata.get("unit_basis", "Belum diketahui"))
if basis.lower() not in {"per 100 gram", "per100g"}:
    st.warning(
        "Metadata model tidak menyatakan basis per 100 gram. Pastikan model dilatih "
        "dengan `--basis per100g` sebelum menggunakan informasi nutrisi pada website."
    )

if food_id_from_query:
    matches = trained_result.foods.loc[
        trained_result.foods["_food_key"].astype(str) == str(food_id_from_query)
    ]
    if matches.empty:
        st.title("Detail makanan")
        st.error("Data makanan tidak ditemukan. Mungkin tautan detail sudah tidak berlaku.")
        if st.button("Kembali ke halaman utama"):
            st.query_params.clear()
            st.rerun()
        st.stop()

    _render_food_detail(matches.iloc[0], str(page_from_query or "profile"))
    st.stop()

if selected_page == PAGE_PROFILE:
    recommendation_result, _ = _make_recommendation_result(trained_result)
    _render_profile_page(recommendation_result)
else:
    _render_nutrient_page(trained_result)

st.divider()
st.caption(
    "Sumber data: Indonesian Food and Drink Nutrition Dataset, Anas Fikri Hanif (Kaggle, 2023). "
    "Aplikasi ini merupakan prototipe penelitian, bukan pengganti konsultasi tenaga kesehatan. "
    "Dataset tidak menyediakan seluruh informasi yang diperlukan untuk menyusun menu klinis "
    "(misalnya natrium, serat, gula, alergi, dan ukuran porsi aktual)."
)
