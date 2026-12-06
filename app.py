"""
Dashboard Analisis Coffee Chain Wars Indonesia 2026
Berdasarkan notebook K3_analisis_coffee_chain_wars.ipynb

Cara menjalankan:
    pip install -r requirements.txt
    streamlit run app.py

Letakkan file indonesia_coffee_chain_wars_enriched_2026.csv di folder yang sama
dengan app.py, atau upload lewat sidebar.
"""
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.formula.api as smf
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Coffee Chain Wars Indonesia 2026", page_icon="☕", layout="wide")

# ------------------------------------------------------------------
# Konstanta (sama dengan notebook)
# ------------------------------------------------------------------
DATA_FILE = "indonesia_coffee_chain_wars_enriched_2026.csv"

NAMA_BARU = {
    "store_transaction_id": "id", "coffee_brand": "merek", "city_location": "kota",
    "store_format": "format", "competitor_density_500m": "pesaing", "base_price_idr": "harga",
    "discount_voucher_pct": "diskon", "order_method": "metode_pesan", "daily_cups_sold": "cangkir",
    "customer_review_rating": "rating", "coffee_beans_type": "biji", "store_amenities": "fasilitas",
    "primary_customer_segment": "segmen", "dwell_time_minutes": "durasi",
    "net_discounted_price_idr": "harga_bersih", "daily_revenue_estimate_idr": "omzet",
    "revenue_per_competitor_density": "omzet_per_pesaing", "price_competitiveness_ratio": "rasio_harga",
    "dwell_time_to_spend_ratio": "rasio_durasi", "cannibalization_risk_index": "kanibalisasi",
    "customer_price_sensitivity_score": "sensitivitas", "outlet_operating_margin_estimate_pct": "margin",
    "customer_brand_loyalty_tier": "loyalitas", "primary_brand_switch_driver": "pemicu_pindah",
    "cot_retail_dynamics_rationale": "narasi", "confidence_score": "skor_keyakinan",
}
KATEGORI = ["merek", "kota", "format", "metode_pesan", "biji", "fasilitas", "segmen", "loyalitas", "pemicu_pindah"]
NUM = ["pesaing", "harga", "diskon", "cangkir", "rating", "durasi", "kanibalisasi", "sensitivitas", "margin"]
TURUNAN = ["harga_bersih", "omzet", "omzet_per_pesaing", "rasio_harga", "rasio_durasi"]

PALET = px.colors.qualitative.Set2
BIRU, MERAH, ABU = "#4C78A8", "#E4572E", "#BBBBBB"


# ------------------------------------------------------------------
# Fungsi bantu (sama dengan notebook)
# ------------------------------------------------------------------
def bintang(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def uji_kruskal(data, kolom, kelompok):
    grup = [g[kolom].values for _, g in data.groupby(kelompok)]
    if len(grup) < 2:
        return np.nan, np.nan, np.nan
    h, p = stats.kruskal(*grup)
    return h, p, h / (len(data) - 1)


def uji_chi2(data, a, b):
    tabel = pd.crosstab(data[a], data[b])
    if min(tabel.shape) < 2:
        return np.nan, np.nan, np.nan
    chi2, p, _, _ = stats.chi2_contingency(tabel)
    v = np.sqrt(chi2 / tabel.values.sum() / (min(tabel.shape) - 1))
    return chi2, p, v


def zscore(s):
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd else s * 0


def rp(x):
    return f"Rp{x:,.0f}".replace(",", ".")


def warna_map(kategori):
    kategori = sorted(kategori)
    return {k: PALET[i % len(PALET)] for i, k in enumerate(kategori)}


def tampil(fig, tinggi=None):
    if tinggi:
        fig.update_layout(height=tinggi)
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")


# ------------------------------------------------------------------
# Muat dan preprocessing data (Bagian 2 dan 4 notebook)
# ------------------------------------------------------------------
@st.cache_data(show_spinner="Memuat dan membersihkan data...")
def muat_data(sumber):
    raw = pd.read_csv(sumber).rename(columns=NAMA_BARU)
    df = raw.copy()
    df = df.drop_duplicates().reset_index(drop=True)
    for c in KATEGORI:
        df[c] = df[c].astype(str).str.strip()

    terpotong = {}
    for c in NUM:
        if abs(df[c].skew()) > 1:
            bawah, atas = df[c].quantile([0.01, 0.99])
            terpotong[c] = int(((df[c] < bawah) | (df[c] > atas)).sum())
            df[c] = df[c].clip(bawah, atas)

    pesaing_per_kota = df.groupby("kota")["pesaing"].mean()
    kota_padat = pesaing_per_kota[pesaing_per_kota >= 5].index.tolist()
    df["tipe_pasar"] = np.where(df["kota"].isin(kota_padat), "Pasar padat", "Pasar longgar")
    df["kelas_kepadatan"] = pd.cut(df["pesaing"], [-1, 3, 6, np.inf],
                                   labels=["Rendah (0-3)", "Sedang (4-6)", "Tinggi (7+)"]).astype(str)
    df["harga_ribu"] = df["harga"] / 1000
    df["log_cangkir"] = np.log(df["cangkir"])
    df["log_durasi"] = np.log(df["durasi"])
    return raw.drop(columns="narasi"), df.drop(columns="narasi"), terpotong, kota_padat


# Sumber data: file lokal atau upload
st.sidebar.title("☕ Coffee Chain Wars")
upload = st.sidebar.file_uploader("Upload CSV (opsional)", type="csv")
if upload is not None:
    sumber = upload
elif os.path.exists(DATA_FILE):
    sumber = DATA_FILE
else:
    st.title("☕ Dashboard Coffee Chain Wars Indonesia 2026")
    st.info(f"Letakkan **{DATA_FILE}** di folder yang sama dengan app.py, atau upload file CSV lewat sidebar.")
    st.stop()

raw, df_all, terpotong, kota_padat = muat_data(sumber)

# ------------------------------------------------------------------
# Filter sidebar
# ------------------------------------------------------------------
st.sidebar.markdown("### Filter data")


def pilih(label, kolom):
    opsi = sorted(df_all[kolom].unique())
    return st.sidebar.multiselect(label, opsi, default=opsi)


f_merek = pilih("Merek", "merek")
f_kota = pilih("Kota", "kota")
f_format = pilih("Format gerai", "format")
f_segmen = pilih("Segmen pelanggan", "segmen")
f_pasar = pilih("Tipe pasar", "tipe_pasar")

df = df_all[
    df_all["merek"].isin(f_merek) & df_all["kota"].isin(f_kota) & df_all["format"].isin(f_format)
    & df_all["segmen"].isin(f_segmen) & df_all["tipe_pasar"].isin(f_pasar)
].copy()

st.sidebar.caption(f"Baris terpilih: **{len(df):,}** dari {len(df_all):,}".replace(",", "."))
if len(df) < 50:
    st.warning("Data setelah filter terlalu sedikit (< 50 baris). Longgarkan filter di sidebar.")
    st.stop()

PAL = {c: warna_map(df_all[c].unique()) for c in
       ["segmen", "loyalitas", "format", "merek", "metode_pesan", "kelas_kepadatan", "tipe_pasar"]}

# ------------------------------------------------------------------
# Header dan KPI
# ------------------------------------------------------------------
st.title("☕ Segmentasi Konsumen & Positioning Coffee Shop Baru di Indonesia")
st.caption("Dataset: Indonesia Retail Coffee Chain Wars 2026 (Kaggle). "
           "Catatan: data tampak diperkaya/disimulasikan, jadi hasil dibaca sebagai pola dalam dataset.")

k = st.columns(6)
k[0].metric("Jumlah gerai", f"{len(df):,}".replace(",", "."))
k[1].metric("Rata-rata harga", rp(df["harga"].mean()))
k[2].metric("Rata-rata diskon", f"{df['diskon'].mean():.1f}%")
k[3].metric("Cangkir / hari", f"{df['cangkir'].mean():,.0f}".replace(",", "."))
k[4].metric("Omzet / hari", rp(df["omzet"].mean()))
k[5].metric("Margin", f"{df['margin'].mean():.1f}%")

tab_data, tab_eda, tab_seg, tab_pos, tab_reg, tab_kes = st.tabs([
    "📋 Data", "🔍 EDA", "👥 Tujuan 1: Segmen", "📍 Tujuan 2: Positioning", "📈 Regresi", "✅ Kesimpulan",
])

# ==================================================================
# TAB 1 — Penjelasan data dan preprocessing
# ==================================================================
with tab_data:
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.subheader("Kamus data")
        deskripsi = {
            "id": "ID unik gerai/transaksi", "merek": "Merek jaringan coffee chain", "kota": "Kota lokasi gerai",
            "format": "Format gerai", "pesaing": "Jumlah gerai pesaing dalam radius 500 m",
            "harga": "Harga dasar per cangkir (Rp)", "diskon": "Besar diskon/voucher (%)",
            "metode_pesan": "Metode pemesanan utama", "cangkir": "Jumlah cangkir terjual per hari",
            "rating": "Rating ulasan pelanggan (3-5)", "biji": "Jenis biji kopi", "fasilitas": "Fasilitas gerai",
            "segmen": "Segmen pelanggan utama", "durasi": "Rata-rata durasi nongkrong (menit)",
            "harga_bersih": "Turunan: harga x (1 - diskon/100)", "omzet": "Turunan: harga bersih x cangkir",
            "omzet_per_pesaing": "Turunan: omzet / (pesaing + 1)", "rasio_harga": "Turunan: rasio daya saing harga",
            "rasio_durasi": "Turunan: rasio durasi terhadap belanja",
            "kanibalisasi": "Indeks risiko kanibalisasi (0-10)", "sensitivitas": "Skor sensitivitas harga (0-10)",
            "margin": "Estimasi margin operasional (%)", "loyalitas": "Tingkat loyalitas pada merek",
            "pemicu_pindah": "Pemicu utama pindah merek", "skor_keyakinan": "Skor keyakinan data",
        }
        asli = {v: k_ for k_, v in NAMA_BARU.items()}
        kamus = pd.DataFrame({
            "nama_asli": pd.Series(asli), "tipe": raw.dtypes.astype(str),
            "jumlah_unik": raw.nunique(), "kosong": raw.isna().sum(), "deskripsi": pd.Series(deskripsi),
        }).loc[raw.columns]
        st.dataframe(kamus, width="stretch", height=420)
    with c2:
        st.subheader("Hasil preprocessing")
        st.dataframe(pd.DataFrame({"hasil": {
            "Jumlah baris": f"{len(raw):,}".replace(",", "."),
            "Sel kosong": int(raw.isna().sum().sum()),
            "Baris duplikat": int(raw.duplicated().sum()),
            "Variabel di-winsorize (1%-99%)": ", ".join(terpotong) or "-",
            "Nilai terpotong": sum(terpotong.values()),
            "Kota pasar padat (pesaing ≥ 5)": ", ".join(kota_padat),
        }}).astype(str), width="stretch")
        st.subheader("Validasi kolom turunan")
        st.dataframe(pd.Series({
            "harga_bersih = harga x (1 - diskon/100)": (raw["harga"] * (1 - raw["diskon"] / 100) - raw["harga_bersih"]).abs().max(),
            "omzet = harga_bersih x cangkir": (raw["harga_bersih"] * raw["cangkir"] - raw["omzet"]).abs().max(),
            "omzet_per_pesaing = omzet / (pesaing + 1)": (raw["omzet"] / (raw["pesaing"] + 1) - raw["omzet_per_pesaing"]).abs().max(),
        }, name="selisih_maksimum").to_frame(), width="stretch")
        st.caption("Kolom turunan tidak dipakai sebagai prediktor regresi dan klaster.")

    st.subheader("Statistik deskriptif (data terfilter)")
    desc = df[NUM + TURUNAN].describe().T
    desc["skewness"] = df[NUM + TURUNAN].skew()
    st.dataframe(desc.style.format("{:,.2f}"), width="stretch")

    with st.expander("Lihat sampel data"):
        st.dataframe(df.head(200), width="stretch")
    st.download_button("⬇️ Unduh data bersih (terfilter)", df.to_csv(index=False).encode(),
                       "coffee_chain_wars_clean.csv", "text/csv")

# ==================================================================
# TAB 2 — EDA
# ==================================================================
with tab_eda:
    st.subheader("Sebaran variabel numerik")
    var = st.selectbox("Pilih variabel", NUM + TURUNAN, index=NUM.index("cangkir"))
    c1, c2 = st.columns([1.4, 1])
    with c1:
        fig = px.histogram(df, x=var, nbins=50, color_discrete_sequence=[BIRU], marginal="box",
                           title=f"{var} (skewness {df[var].skew():.2f}; garis = median)")
        fig.add_vline(df[var].median(), line_dash="dash", line_color="black")
        tampil(fig, 400)
    with c2:
        q1, q3 = df[NUM].quantile(0.25), df[NUM].quantile(0.75)
        iqr = q3 - q1
        pencilan = ((df[NUM] < q1 - 1.5 * iqr) | (df[NUM] > q3 + 1.5 * iqr)).sum()
        st.markdown("**Pencilan (aturan IQR)**")
        st.dataframe(pd.DataFrame({"pencilan_IQR": pencilan, "persen": pencilan / len(df) * 100,
                                   "skewness": df[NUM].skew()}).style.format("{:,.2f}"),
                     width="stretch", height=360)

    st.subheader("Frekuensi variabel kategorik")
    kat = st.selectbox("Pilih variabel kategorik", KATEGORI + ["tipe_pasar", "kelas_kepadatan"])
    frek = df[kat].value_counts().sort_values()
    fig = px.bar(x=frek.values, y=frek.index, orientation="h", text=(frek / len(df) * 100).round(1).astype(str) + "%",
                 color_discrete_sequence=[PALET[KATEGORI.index(kat) % 8] if kat in KATEGORI else BIRU],
                 labels={"x": "Jumlah", "y": ""})
    tampil(fig, max(300, 30 * len(frek)))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Korelasi Spearman")
        kor = df[NUM + TURUNAN].corr(method="spearman")
        fig = px.imshow(kor, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        fig.update_traces(textfont_size=8)
        tampil(fig, 560)
    with c2:
        st.subheader("Hubungan dua variabel")
        cx, cy = st.columns(2)
        x = cx.selectbox("Sumbu X", NUM, index=NUM.index("harga"))
        y = cy.selectbox("Sumbu Y", NUM, index=NUM.index("cangkir"))
        contoh = df.sample(min(4000, len(df)), random_state=1)
        rho = stats.spearmanr(df[x], df[y])[0]
        fig = px.scatter(contoh, x=x, y=y, opacity=0.3, trendline="ols",
                         trendline_color_override=MERAH, title=f"{x} vs {y} (rho = {rho:.2f})")
        fig.update_traces(marker_size=4)
        tampil(fig, 470)

    st.subheader("Rata-rata menurut kelompok")
    kel = st.radio("Kelompokkan menurut", ["merek", "format", "kota", "segmen"], horizontal=True)
    rata = df.groupby(kel)[["harga", "diskon", "cangkir", "margin", "kanibalisasi", "rating"]].mean()
    fig = make_subplots(rows=2, cols=3, subplot_titles=list(rata.columns))
    for i, c in enumerate(rata.columns):
        fig.add_bar(x=rata.index, y=rata[c], row=i // 3 + 1, col=i % 3 + 1,
                    marker_color=PALET[i], showlegend=False)
    fig.update_xaxes(tickangle=30, tickfont_size=9)
    tampil(fig, 620)

# ==================================================================
# TAB 3 — Tujuan 1: Segmen
# ==================================================================
with tab_seg:
    c1, c2 = st.columns(2)
    for col, c in zip([c1, c2], ["segmen", "loyalitas"]):
        persen = df[c].value_counts(normalize=True).mul(100).sort_values()
        fig = px.bar(x=persen.values, y=persen.index, orientation="h", text=persen.round(1).astype(str) + "%",
                     color=persen.index, color_discrete_map=PAL[c], title=f"Komposisi {c}",
                     labels={"x": "Persen (%)", "y": ""})
        fig.update_layout(showlegend=False)
        with col:
            tampil(fig, 330)

    st.subheader("Profil rata-rata tiap segmen")
    profil = df.groupby("segmen")[NUM].mean()
    zp = profil.apply(zscore)
    fig = px.imshow(zp, color_continuous_scale="RdYlBu_r", color_continuous_midpoint=0, aspect="auto",
                    labels={"color": "Skor relatif (z)"})
    fig.update_traces(text=profil.round(1).values, texttemplate="%{text}")
    tampil(fig, 360)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Uji Kruskal-Wallis (numerik vs segmen)**")
        hasil = []
        for c in NUM:
            h, p, e2 = uji_kruskal(df, c, "segmen")
            hasil.append({"variabel": c, "H": h, "p_value": p, "epsilon2": e2, "sig": bintang(p) if pd.notna(p) else "-"})
        uji_num = pd.DataFrame(hasil).set_index("variabel").sort_values("epsilon2", ascending=False)
        st.dataframe(uji_num.style.format({"H": "{:,.1f}", "p_value": "{:.2e}", "epsilon2": "{:.3f}"}),
                     width="stretch")
        st.caption("epsilon²: < 0,01 diabaikan; 0,01-0,06 kecil; 0,06-0,14 sedang; > 0,14 besar")
    with c2:
        st.markdown("**Uji chi-square (kategorik vs segmen)**")
        hasil = []
        for c in ["format", "metode_pesan", "fasilitas", "biji", "merek", "loyalitas", "pemicu_pindah", "tipe_pasar"]:
            chi2, p, v = uji_chi2(df, "segmen", c)
            hasil.append({"variabel": c, "chi2": chi2, "p_value": p, "cramers_v": v, "sig": bintang(p) if pd.notna(p) else "-"})
        uji_kat = pd.DataFrame(hasil).set_index("variabel").sort_values("cramers_v", ascending=False)
        st.dataframe(uji_kat.style.format({"chi2": "{:,.1f}", "p_value": "{:.2e}", "cramers_v": "{:.3f}"}),
                     width="stretch")
        st.caption("Cramér's V: < 0,10 lemah; 0,10-0,30 sedang; > 0,30 kuat")

    st.subheader("Sebaran variabel per segmen")
    var_seg = st.selectbox("Variabel", NUM, index=NUM.index("sensitivitas"), key="var_seg")
    fig = px.box(df, x="segmen", y=var_seg, color="segmen", color_discrete_map=PAL["segmen"], points=False,
                 title=f"{var_seg} per segmen (epsilon² = {uji_num.loc[var_seg, 'epsilon2']:.3f})")
    fig.update_layout(showlegend=False, xaxis_title="")
    tampil(fig, 420)

    st.subheader("Durasi nongkrong: hanya pelanggan dine-in yang menetap lama")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(df, x="metode_pesan", y="durasi", color="metode_pesan",
                     color_discrete_map=PAL["metode_pesan"], points=False, title="Durasi menurut metode pesan")
        fig.update_layout(showlegend=False, xaxis_title="")
        tampil(fig, 400)
    with c2:
        dine_in = df[df["metode_pesan"] == "Dine-In POS Cashier"]
        if len(dine_in) > 10:
            h, p, e2 = uji_kruskal(dine_in, "durasi", "segmen")
            fig = px.box(dine_in, x="segmen", y="durasi", color="segmen", color_discrete_map=PAL["segmen"],
                         points=False, title=f"Durasi dine-in per segmen (epsilon² = {e2:.3f}, {bintang(p)})")
            fig.update_layout(showlegend=False, xaxis_title="")
            tampil(fig, 400)
    lama = (df["durasi"] > 30).groupby(df["metode_pesan"]).mean().mul(100)
    st.dataframe(lama.rename("% durasi > 30 menit").to_frame().T.style.format("{:.1f}"), width="stretch")

    st.subheader("Preferensi kategorik tiap segmen (tiap baris = 100%)")
    var_kat = st.radio("Variabel", ["format", "pemicu_pindah", "metode_pesan", "loyalitas", "merek"], horizontal=True)
    persen = pd.crosstab(df["segmen"], df[var_kat], normalize="index") * 100
    fig = px.imshow(persen, text_auto=".0f", color_continuous_scale="YlGnBu", aspect="auto", labels={"color": "%"})
    tampil(fig, 380)

    st.subheader("Persona ringkas tiap segmen")

    def dominan(seri):
        frek = seri.value_counts(normalize=True)
        return f"{frek.index[0]} ({frek.iloc[0] * 100:.0f}%)"

    persona = df.groupby("segmen").agg(
        sensitivitas=("sensitivitas", "mean"), durasi_median=("durasi", "median"),
        cangkir=("cangkir", "mean"), margin=("margin", "mean"),
        format_dominan=("format", dominan), pemicu_pindah_dominan=("pemicu_pindah", dominan),
    )
    persona.insert(0, "porsi_%", df["segmen"].value_counts(normalize=True) * 100)
    st.dataframe(persona.style.format({"porsi_%": "{:.1f}", "sensitivitas": "{:.2f}", "durasi_median": "{:.0f}",
                                       "cangkir": "{:.0f}", "margin": "{:.1f}"}), width="stretch")

    st.subheader("Dimensi loyalitas")
    c1, c2 = st.columns([1.2, 1])
    with c1:
        var_loy = st.selectbox("Variabel", ["sensitivitas", "diskon", "margin", "cangkir", "rating"], key="var_loy")
        h, p, e2 = uji_kruskal(df, var_loy, "loyalitas")
        fig = px.box(df, x="loyalitas", y=var_loy, color="loyalitas", color_discrete_map=PAL["loyalitas"],
                     points=False, title=f"{var_loy} per loyalitas (epsilon² = {e2:.3f})")
        fig.update_layout(showlegend=False, xaxis_title="")
        tampil(fig, 400)
    with c2:
        st.dataframe(df.groupby("loyalitas")[["sensitivitas", "diskon", "cangkir", "margin", "rating", "durasi"]]
                     .mean().style.format("{:.2f}"), width="stretch")
        rows = []
        for c in ["pemicu_pindah", "merek", "format", "segmen"]:
            _, p, v = uji_chi2(df, "loyalitas", c)
            rows.append({"loyalitas x": c, "Cramér's V": v, "sig": bintang(p) if pd.notna(p) else "-"})
        st.dataframe(pd.DataFrame(rows).set_index("loyalitas x").style.format({"Cramér's V": "{:.3f}"}),
                     width="stretch")

    # ---- K-Means ----
    st.subheader("Klaster perilaku (K-Means)")
    FITUR = ["sensitivitas", "log_durasi", "diskon", "harga", "cangkir", "rating"]

    @st.cache_data(show_spinner="Menghitung K-Means...")
    def hitung_kmeans(data):
        X = StandardScaler().fit_transform(data[FITUR])
        rng = np.random.RandomState(42)
        contoh = rng.choice(len(X), size=min(5000, len(X)), replace=False)
        hasil = []
        for k_ in range(2, 9):
            km = KMeans(n_clusters=k_, n_init=10, random_state=42).fit(X)
            hasil.append((k_, km.inertia_, silhouette_score(X[contoh], km.labels_[contoh])))
        hasil = pd.DataFrame(hasil, columns=["k", "inertia", "silhouette"])
        pc = PCA(n_components=2, random_state=42).fit_transform(X)
        return X, hasil, pc

    if st.checkbox("Jalankan analisis klaster (butuh beberapa detik)", value=True):
        X, hasil_k, pc = hitung_kmeans(df[FITUR])
        k_terbaik = int(hasil_k.loc[hasil_k["silhouette"].idxmax(), "k"])
        K = st.slider("Jumlah klaster (k)", 2, 8, k_terbaik, help=f"k dengan silhouette tertinggi: {k_terbaik}")
        label = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(X)
        dk = df.assign(klaster=label.astype(str))
        ari = adjusted_rand_score(dk["segmen"], dk["klaster"])

        m = st.columns(3)
        m[0].metric("k dipakai", K)
        m[1].metric("Silhouette", f"{hasil_k.set_index('k').loc[K, 'silhouette']:.3f}")
        m[2].metric("ARI klaster vs segmen", f"{ari:.3f}", help="0 = tidak sejalan, 1 = identik")

        c1, c2 = st.columns(2)
        with c1:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_scatter(x=hasil_k["k"], y=hasil_k["inertia"], name="Inertia (elbow)", line_color=BIRU)
            fig.add_scatter(x=hasil_k["k"], y=hasil_k["silhouette"], name="Silhouette", line_color=MERAH, secondary_y=True)
            fig.update_layout(title="Metode elbow dan skor silhouette", xaxis_title="k")
            tampil(fig, 380)
        with c2:
            idx = np.arange(0, len(dk), 2)
            fig = px.scatter(x=pc[idx, 0], y=pc[idx, 1], color=dk["klaster"].values[idx],
                             color_discrete_sequence=PALET, opacity=0.5,
                             labels={"x": "PC1", "y": "PC2", "color": "Klaster"},
                             title="Sebaran klaster (dua komponen utama)")
            fig.update_traces(marker_size=4)
            tampil(fig, 380)

        c1, c2 = st.columns(2)
        with c1:
            profil_k = dk.groupby("klaster")[["sensitivitas", "durasi", "diskon", "harga", "cangkir", "rating"]].mean()
            profil_k.insert(0, "porsi_%", dk["klaster"].value_counts(normalize=True).sort_index() * 100)
            zk = profil_k.drop(columns="porsi_%").apply(zscore)
            fig = px.imshow(zk, color_continuous_scale="RdYlBu_r", color_continuous_midpoint=0, aspect="auto",
                            title="Profil rata-rata tiap klaster")
            fig.update_traces(text=profil_k.drop(columns="porsi_%").round(1).values, texttemplate="%{text}")
            tampil(fig, 360)
        with c2:
            fig = px.imshow(pd.crosstab(dk["klaster"], dk["segmen"], normalize="index") * 100, text_auto=".0f",
                            color_continuous_scale="YlGnBu", aspect="auto", title="Komposisi segmen dalam klaster (%)")
            tampil(fig, 360)
        st.dataframe(profil_k.style.format("{:,.2f}"), width="stretch")

# ==================================================================
# TAB 4 — Tujuan 2: Positioning
# ==================================================================
with tab_pos:
    st.subheader("Peta positioning merek")
    merek = df.groupby("merek").agg(
        n=("id", "size"), harga=("harga", "mean"), diskon=("diskon", "mean"), cangkir=("cangkir", "mean"),
        margin=("margin", "mean"), rating=("rating", "mean"), kanibalisasi=("kanibalisasi", "mean"),
        pesaing=("pesaing", "mean"), omzet=("omzet", "mean"), sensitivitas=("sensitivitas", "mean"),
    ).reset_index()

    def peta(x, y, ukuran, judul):
        fig = px.scatter(merek, x=x, y=y, size=ukuran, color="merek", text="merek",
                         color_discrete_map=PAL["merek"], size_max=60, title=judul, hover_data=["rating", "n"])
        fig.update_traces(textposition="middle center", marker_line_color="black", marker_line_width=1)
        fig.add_vline(merek[x].mean(), line_dash="dash", line_color="gray")
        fig.add_hline(merek[y].mean(), line_dash="dash", line_color="gray")
        fig.update_layout(showlegend=False)
        return fig

    c1, c2 = st.columns(2)
    with c1:
        tampil(peta("harga", "diskon", "cangkir", "Harga vs diskon (ukuran = cangkir/hari)"), 450)
    with c2:
        tampil(peta("cangkir", "margin", "harga", "Volume vs margin (ukuran = harga)"), 450)
    st.dataframe(merek.set_index("merek").style.format("{:,.2f}"), width="stretch")

    st.subheader("Kondisi persaingan")
    indikator = ["cangkir", "margin", "kanibalisasi", "omzet"]
    rho_tab = pd.DataFrame({c: stats.spearmanr(df["pesaing"], df[c]) for c in indikator},
                           index=["rho", "p_value"]).T
    c1, c2 = st.columns([1, 2.2])
    with c1:
        st.markdown("**Korelasi Spearman: kepadatan pesaing vs kinerja**")
        st.dataframe(rho_tab.style.format({"rho": "{:.3f}", "p_value": "{:.2e}"}), width="stretch")
        var_kp = st.selectbox("Indikator", indikator, index=2)
    with c2:
        urut = sorted(df["kelas_kepadatan"].unique())
        h, p, e2 = uji_kruskal(df, var_kp, "kelas_kepadatan")
        fig = px.box(df, x="kelas_kepadatan", y=var_kp, color="kelas_kepadatan", category_orders={"kelas_kepadatan": urut},
                     color_discrete_map=PAL["kelas_kepadatan"], points=False,
                     title=f"{var_kp} menurut kepadatan pesaing (epsilon² = {e2:.3f}, {bintang(p)})")
        fig.update_layout(showlegend=False, xaxis_title="Kepadatan pesaing")
        tampil(fig, 400)

    c1, c2 = st.columns(2)
    for col, c in zip([c1, c2], ["format", "kota"]):
        g = df.groupby(c)[["pesaing", "kanibalisasi"]].mean().sort_values("pesaing")
        fig = go.Figure()
        fig.add_bar(y=g.index, x=g["pesaing"], orientation="h", name="pesaing", marker_color=BIRU)
        fig.add_bar(y=g.index, x=g["kanibalisasi"], orientation="h", name="kanibalisasi", marker_color=MERAH)
        fig.update_layout(barmode="group", title=f"Persaingan menurut {c}")
        with col:
            tampil(fig, max(380, 28 * len(g)))

    st.subheader("Konsentrasi pasar per kota (HHI berbasis cangkir terjual)")
    volume = df.groupby(["kota", "merek"])["cangkir"].sum().unstack(fill_value=0)
    pangsa = volume.div(volume.sum(axis=1), axis=0)
    kota = pd.DataFrame({
        "n_gerai": df.groupby("kota").size(), "pesaing": df.groupby("kota")["pesaing"].mean(),
        "kanibalisasi": df.groupby("kota")["kanibalisasi"].mean(), "cangkir": df.groupby("kota")["cangkir"].mean(),
        "margin": df.groupby("kota")["margin"].mean(), "HHI": (pangsa ** 2).sum(axis=1) * 10000,
        "merek_dominan": pangsa.idxmax(axis=1), "pangsa_dominan_%": pangsa.max(axis=1) * 100,
    }).sort_values("HHI")
    kota["catatan"] = np.where(kota["n_gerai"] < 100, "n kecil", "")
    c1, c2 = st.columns([1, 1.4])
    with c1:
        fig = px.bar(kota, x="HHI", y=kota.index, orientation="h",
                     color=np.where(kota["catatan"] == "n kecil", "n kecil (< 100)", "n ≥ 100"),
                     color_discrete_map={"n kecil (< 100)": ABU, "n ≥ 100": BIRU},
                     title="HHI per kota (garis merah = 2.500)", labels={"y": "", "color": ""})
        fig.add_vline(2500, line_dash="dash", line_color=MERAH)
        tampil(fig, 520)
    with c2:
        fig = px.imshow(pangsa.loc[kota.index] * 100, text_auto=".0f", color_continuous_scale="YlGnBu",
                        aspect="auto", title="Pangsa pasar merek per kota (%)", labels={"color": "%"})
        tampil(fig, 520)
    st.dataframe(kota.style.format({c: "{:,.2f}" for c in kota.columns if c not in ["merek_dominan", "catatan", "n_gerai"]}),
                 width="stretch")
    st.caption("HHI: < 1.500 tidak terkonsentrasi; 1.500-2.500 moderat; > 2.500 terkonsentrasi.")

    st.subheader("Kinerja format gerai")
    format_gerai = df.groupby("format").agg(
        n=("id", "size"), cangkir=("cangkir", "mean"), omzet=("omzet", "mean"), margin=("margin", "mean"),
        kanibalisasi=("kanibalisasi", "mean"), pesaing=("pesaing", "mean"), harga=("harga", "mean"),
        diskon=("diskon", "mean"), rating=("rating", "mean"),
    ).reset_index()
    c1, c2 = st.columns(2)
    with c1:
        fig = px.scatter(format_gerai, x="cangkir", y="margin", size="n", color="format",
                         color_discrete_map=PAL["format"], size_max=55,
                         title="Volume vs margin (ukuran = jumlah gerai)",
                         labels={"cangkir": "cangkir/hari", "margin": "margin (%)"})
        fig.update_traces(marker_line_color="black", marker_line_width=1)
        tampil(fig, 420)
    with c2:
        var_fmt = st.selectbox("Indikator per format", ["omzet", "kanibalisasi", "cangkir", "margin"])
        h, p, e2 = uji_kruskal(df, var_fmt, "format")
        fig = px.box(df, x="format", y=var_fmt, color="format", color_discrete_map=PAL["format"], points=False,
                     title=f"{var_fmt} per format (epsilon² = {e2:.3f}, {bintang(p)})")
        fig.update_layout(showlegend=False, xaxis_title="")
        tampil(fig, 380)
    st.dataframe(format_gerai.set_index("format").style.format("{:,.2f}"), width="stretch")

    fig = px.imshow(pd.crosstab(df["segmen"], df["format"], normalize="columns") * 100, text_auto=".0f",
                    color_continuous_scale="YlGnBu", aspect="auto",
                    title="Komposisi segmen pelanggan pada tiap format gerai (tiap kolom = 100%)")
    tampil(fig, 380)

    st.subheader("Matriks peluang pasar: format gerai x tipe pasar")
    st.caption("Skor peluang = w₁·z(omzet) + w₂·z(margin) − w₃·z(pesaing) − w₄·z(kanibalisasi). "
               "Bobot default = 1 (sama dengan notebook); ubah sesuai strategi usaha.")
    b = st.columns(4)
    w_omzet = b[0].slider("Bobot omzet", 0.0, 2.0, 1.0, 0.1)
    w_margin = b[1].slider("Bobot margin", 0.0, 2.0, 1.0, 0.1)
    w_pesaing = b[2].slider("Bobot pesaing", 0.0, 2.0, 1.0, 0.1)
    w_kanib = b[3].slider("Bobot kanibalisasi", 0.0, 2.0, 1.0, 0.1)

    sel = df.groupby(["format", "tipe_pasar"]).agg(
        n=("id", "size"), omzet=("omzet", "mean"), margin=("margin", "mean"),
        pesaing=("pesaing", "mean"), kanibalisasi=("kanibalisasi", "mean"), cangkir=("cangkir", "mean"),
    )
    sel = sel[sel["n"] >= 30].copy()
    if len(sel) >= 2:
        sel["skor_peluang"] = (w_omzet * zscore(sel["omzet"]) + w_margin * zscore(sel["margin"])
                               - w_pesaing * zscore(sel["pesaing"]) - w_kanib * zscore(sel["kanibalisasi"]))
        sel = sel.sort_values("skor_peluang", ascending=False)
        c1, c2 = st.columns(2)
        with c1:
            fig = px.imshow(sel["skor_peluang"].unstack("tipe_pasar"), text_auto=".2f",
                            color_continuous_scale="RdYlGn", color_continuous_midpoint=0, aspect="auto",
                            title="Skor peluang", labels={"color": "Skor"})
            tampil(fig, 400)
        with c2:
            urut = sel["skor_peluang"].sort_values()
            lab = [f"{f.split(' /')[0]} | {t}" for f, t in urut.index]
            fig = px.bar(x=urut.values, y=lab, orientation="h",
                         color=np.where(urut.values > 0, "positif", "negatif"),
                         color_discrete_map={"positif": BIRU, "negatif": MERAH},
                         title="Peringkat skor peluang", labels={"x": "Skor", "y": "", "color": ""})
            tampil(fig, 400)
        st.dataframe(sel.style.format("{:,.2f}"), width="stretch")
    else:
        st.info("Kombinasi format x tipe pasar dengan n ≥ 30 terlalu sedikit untuk dibandingkan.")

# ==================================================================
# TAB 5 — Regresi OLS
# ==================================================================
with tab_reg:
    st.subheader("Regresi OLS: faktor yang berhubungan dengan volume dan margin")
    st.caption("Galat baku robust HC3. Kolom turunan tidak dipakai sebagai prediktor. "
               "Kategori dibandingkan dengan kategori acuan (pertama menurut abjad).")

    @st.cache_data(show_spinner="Menghitung regresi...")
    def hitung_regresi(data):
        numerik = ["harga_ribu", "diskon", "pesaing", "rating", "log_durasi", "sensitivitas", "kanibalisasi"]
        kategorik = [c for c in ["merek", "format", "segmen", "metode_pesan", "fasilitas", "biji"]
                     if data[c].nunique() > 1]
        prediktor = " + ".join(numerik + [f"C({c})" for c in kategorik])
        hasil = {}
        for nama, y in [("Volume (log cangkir/hari)", "log_cangkir"), ("Margin operasional (%)", "margin")]:
            m = smf.ols(f"{y} ~ {prediktor}", data=data).fit(cov_type="HC3")
            ci = m.conf_int()
            t = pd.DataFrame({"koef": m.params, "std_err": m.bse, "p_value": m.pvalues,
                              "bawah": ci[0], "atas": ci[1]}).drop("Intercept")
            t["sig"] = t["p_value"].map(bintang)
            t.index = [i.replace("C(", "").replace(")[T.", ": ").replace("]", "") for i in t.index]
            hasil[nama] = (t, m.rsquared, m.rsquared_adj, int(m.nobs))
        return hasil

    try:
        regresi = hitung_regresi(df[["log_cangkir", "margin", "harga_ribu", "diskon", "pesaing", "rating", "log_durasi",
                                     "sensitivitas", "kanibalisasi", "merek", "format", "segmen", "metode_pesan",
                                     "fasilitas", "biji"]])
        pilih_model = st.radio("Model", list(regresi), horizontal=True)
        t, r2, r2a, n = regresi[pilih_model]
        m = st.columns(3)
        m[0].metric("R²", f"{r2:.3f}")
        m[1].metric("Adj. R²", f"{r2a:.3f}")
        m[2].metric("n", f"{n:,}".replace(",", "."))

        t = t.sort_values("koef")
        warna_titik = [BIRU if s != "ns" else ABU for s in t["sig"]]
        fig = go.Figure()
        fig.add_scatter(x=t["koef"], y=t.index, mode="markers", marker=dict(color=warna_titik, size=9),
                        error_x=dict(type="data", symmetric=False, array=t["atas"] - t["koef"],
                                     arrayminus=t["koef"] - t["bawah"], color=ABU),
                        hovertemplate="%{y}<br>koef = %{x:.4f}<extra></extra>")
        fig.add_vline(0, line_color="black")
        fig.update_layout(title=f"{pilih_model} (biru = signifikan 5%; selang kepercayaan 95%)",
                          yaxis_tickfont_size=10)
        tampil(fig, max(500, 22 * len(t)))

        st.markdown("**Koefisien signifikan (p < 0,05)**")
        st.dataframe(t[t["p_value"] < 0.05].sort_values("p_value")[["koef", "std_err", "p_value", "sig"]]
                     .style.format({"koef": "{:.4f}", "std_err": "{:.4f}", "p_value": "{:.2e}"}),
                     width="stretch")
        if pilih_model.startswith("Volume"):
            st.caption("Model volume memakai log cangkir: koefisien dibaca sebagai perubahan proporsional "
                       "(mis. 0,10 ≈ +10%).")
    except Exception as e:
        st.error(f"Regresi tidak dapat dihitung untuk data terfilter ini: {e}")

# ==================================================================
# TAB 6 — Kesimpulan (dari notebook, berdasarkan data penuh)
# ==================================================================
with tab_kes:
    st.info("Kesimpulan di bawah berasal dari notebook dan dihitung pada **data penuh** (tanpa filter).")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
### Tujuan 1: karakteristik dan preferensi segmen
- Lima segmen dibedakan terutama oleh **sensitivitas harga** (pekerja kantor paling rendah, mahasiswa paling tinggi),
  **format gerai yang digunakan**, dan **pemicu pindah merek**. Harga, diskon, rating, merek, biji, fasilitas, dan
  metode pesan hampir tidak berbeda antar segmen.
- **Pekerja kantor (35,8%)** dan **mahasiswa/Gen Z (31,6%)** adalah segmen terbesar. Pekerja kantor terpusat di lobi
  kantor dan paling tidak sensitif harga; mahasiswa sensitif harga dan berpusat di ruko dan kiosk mal. Kurir ojol
  terpusat di cloud kitchen dan paling mudah pindah karena pesaing lebih murah.
- **Loyalitas** berkaitan dengan merek dan pemicu pindah, bukan dengan segmen. Pencari promo menggerus margin
  (diskon rata-rata 38,6%, margin 24,0%), sedangkan loyalis bermargin tinggi (36,5%).
""")
    with c2:
        st.markdown("""
### Tujuan 2: dasar positioning coffee shop baru
1. **Pekerja kantor di lobi kantor** (pasar longgar): volume dan omzet tertinggi, segmen terbesar, paling tidak
   sensitif harga. Posisi: kualitas dan konsistensi rasa, bukan perang diskon (+1 poin diskon ≈ −0,37 poin margin).
2. **Format ramping (cloud kitchen atau drive-thru)**: margin tertinggi (32-35%) dan kanibalisasi terendah, tetapi
   volume 386-448 cangkir/hari. Segmennya sensitif harga, jadi harga harus kompetitif.
3. **Hindari kiosk mal di pasar padat**: margin terendah (25,4%), kanibalisasi tertinggi, skor peluang terburuk.
4. **Persaingan** tidak menurunkan volume atau margin per gerai, tetapi menaikkan risiko kanibalisasi. Pasar sudah
   terkonsentrasi (Tomoro memimpin di hampir semua kota), jadi masuk lewat diferensiasi, bukan perang harga.
5. **Celah harga**: harga menengah (± Rp19-22 ribu) dengan rating tinggi dan diskon sedang belum diisi merek mana pun.
""")
    st.caption("Catatan kehati-hatian: pola yang sangat rapi dan kolom narasi per baris menunjukkan data ini diperkaya "
               "atau disimulasikan. Hasil dibaca sebagai pola dalam dataset, bukan bukti perilaku pasar sebenarnya.")
