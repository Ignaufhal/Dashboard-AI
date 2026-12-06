"""
Dashboard Analisis Coffee Chain Wars Indonesia 2026
Berdasarkan notebook K3_analisis_coffee_chain_wars.ipynb

Cara menjalankan:
    pip install -r requirements.txt
    streamlit run app.py
"""
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import statsmodels.formula.api as smf
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Coffee Chain Wars Indonesia 2026", page_icon="☕", layout="wide")

# ==================================================================
# DESAIN: palet warna, template grafik, dan CSS
# ==================================================================
KOPI = {
    "espresso": "#3B2A20", "kopi": "#6F4E37", "karamel": "#9C6644", "latte": "#C9A27E",
    "krim": "#F3EBDD", "susu": "#FBF8F3", "sage": "#7A9E7E", "teal": "#3E7C87",
    "terakota": "#C8553D", "emas": "#E0A458", "abu": "#B8ADA3",
}
# Palet kategorik: kontras jelas tapi tetap senada
PALET = ["#6F4E37", "#3E7C87", "#E0A458", "#7A9E7E", "#C8553D", "#8E6C8A", "#C9A27E", "#4A5D79"]
SKALA_URUT = [[0, "#FBF8F3"], [0.35, "#E8D3B9"], [0.7, "#B07D56"], [1, "#4A3224"]]       # sekuensial kopi
SKALA_DIV = [[0, "#3E7C87"], [0.5, "#FBF8F3"], [1, "#C8553D"]]                            # divergen teal-terakota
SKALA_PELUANG = [[0, "#C8553D"], [0.5, "#FBF8F3"], [1, "#5E8C61"]]                        # merah-hijau lembut
POSITIF, NEGATIF, NETRAL = "#5E8C61", "#C8553D", "#C9BFB5"

pio.templates["kopi"] = go.layout.Template(
    layout=dict(
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=KOPI["espresso"]),
        title=dict(font=dict(size=15, color=KOPI["espresso"]), x=0, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=PALET,
        xaxis=dict(gridcolor="#EDE4D6", zerolinecolor="#DCCFBE", linecolor="#DCCFBE"),
        yaxis=dict(gridcolor="#EDE4D6", zerolinecolor="#DCCFBE", linecolor="#DCCFBE"),
        hoverlabel=dict(bgcolor="white", font_size=12),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
)
pio.templates.default = "plotly_white+kopi"

st.markdown(f"""
<style>
    .block-container {{padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px;}}
    h1, h2, h3 {{color: {KOPI['espresso']}; letter-spacing: -0.01em;}}
    /* Header hero */
    .hero {{background: linear-gradient(120deg, {KOPI['espresso']} 0%, {KOPI['kopi']} 55%, {KOPI['karamel']} 100%);
            border-radius: 18px; padding: 28px 32px; color: #FBF8F3; margin-bottom: 1.2rem;}}
    .hero h1 {{color: #FBF8F3; font-size: 1.9rem; margin: 0 0 .35rem 0; line-height: 1.25;}}
    .hero p {{color: #EADCC8; margin: 0; font-size: .95rem;}}
    /* Kartu KPI */
    .kpi {{background: white; border: 1px solid #EADFCF; border-radius: 14px; padding: 16px 18px;
           box-shadow: 0 1px 3px rgba(59,42,32,.06); height: 100%;}}
    .kpi .label {{font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; color: #8A7563;}}
    .kpi .nilai {{font-size: 1.55rem; font-weight: 700; color: {KOPI['espresso']}; margin-top: 2px;}}
    .kpi .sub {{font-size: .78rem; color: #A08C7A;}}
    /* Kartu temuan / persona */
    .kartu {{background: white; border: 1px solid #EADFCF; border-left: 5px solid {KOPI['karamel']};
             border-radius: 12px; padding: 14px 18px; margin-bottom: 12px;}}
    .kartu h4 {{margin: 0 0 6px 0; font-size: 1rem; color: {KOPI['espresso']};}}
    .kartu p, .kartu li {{margin: 0; font-size: .9rem; color: #4A3A2F;}}
    .kartu .angka {{font-weight: 700; color: {KOPI['karamel']};}}
    .judul-bagian {{font-size: 1.25rem; font-weight: 700; color: {KOPI['espresso']};
                    margin: 1.6rem 0 .2rem 0; padding-bottom: .3rem; border-bottom: 2px solid #EADFCF;}}
    .ket {{color: #8A7563; font-size: .88rem; margin-bottom: .6rem;}}
    /* Tab */
    .stTabs [data-baseweb="tab-list"] {{gap: 6px; border-bottom: 1px solid #EADFCF;}}
    .stTabs [data-baseweb="tab"] {{background: #F3EBDD; border-radius: 10px 10px 0 0; padding: 0 16px; height: 42px;}}
    .stTabs [aria-selected="true"] {{background: {KOPI['kopi']} !important; color: #FBF8F3 !important;}}
    .stTabs [aria-selected="true"] p {{color: #FBF8F3 !important;}}
    /* Sidebar */
    section[data-testid="stSidebar"] {{background: {KOPI['krim']};}}
    div[data-testid="stExpander"] {{background: white; border-radius: 12px; border: 1px solid #EADFCF;}}
</style>
""", unsafe_allow_html=True)

# ==================================================================
# KONSTANTA DATA (sama dengan notebook)
# ==================================================================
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
# Label tampilan yang lebih ringkas (bahasa Indonesia)
LABEL = {
    "merek": {"Fore Coffee": "Fore", "Kopi Janji Jiwa": "Janji Jiwa", "Kopi Kenangan": "Kenangan",
              "Point Coffee": "Point", "Tomoro Coffee": "Tomoro"},
    "format": {"Mall Kiosk": "Kiosk Mal", "Standalone Shophouse / Ruko": "Ruko",
               "Office Tower Lobby": "Lobi Kantor", "Drive-Thru Highway": "Drive-Thru",
               "Cloud Kitchen / Delivery Only": "Cloud Kitchen"},
    "metode_pesan": {"Dine-In POS Cashier": "Dine-in", "Mobile App Pickup": "Pickup Aplikasi",
                     "Online Ojol Delivery": "Delivery Ojol"},
    "segmen": {"College Students & Gen Z": "Mahasiswa & Gen Z", "Residential Families": "Keluarga",
               "Office Corporate Workers": "Pekerja Kantor", "Transit Commuters": "Komuter Transit",
               "Delivery Couriers / Ojol": "Kurir Ojol"},
    "loyalitas": {"Promo-Chaser-Opportunist": "Pencari Promo", "Value-Conscious-Regular": "Pelanggan Rutin",
                  "Die-Hard-Loyalist": "Loyalis", "At-Risk-Churn-Switcher": "Rawan Pindah"},
}
KATEGORI = ["merek", "kota", "format", "metode_pesan", "biji", "fasilitas", "segmen", "loyalitas", "pemicu_pindah"]
NUM = ["pesaing", "harga", "diskon", "cangkir", "rating", "durasi", "kanibalisasi", "sensitivitas", "margin"]
TURUNAN = ["harga_bersih", "omzet", "omzet_per_pesaing", "rasio_harga", "rasio_durasi"]
NAMA_VAR = {
    "pesaing": "Pesaing (500 m)", "harga": "Harga dasar (Rp)", "diskon": "Diskon (%)", "cangkir": "Cangkir/hari",
    "rating": "Rating", "durasi": "Durasi nongkrong (mnt)", "kanibalisasi": "Indeks kanibalisasi",
    "sensitivitas": "Sensitivitas harga", "margin": "Margin (%)", "omzet": "Omzet/hari (Rp)",
    "harga_bersih": "Harga bersih (Rp)", "omzet_per_pesaing": "Omzet per pesaing", "rasio_harga": "Rasio harga",
    "rasio_durasi": "Rasio durasi", "format": "Format gerai", "pemicu_pindah": "Pemicu pindah merek",
    "metode_pesan": "Metode pesan", "loyalitas": "Loyalitas", "merek": "Merek", "segmen": "Segmen",
    "fasilitas": "Fasilitas", "biji": "Jenis biji", "tipe_pasar": "Tipe pasar", "kota": "Kota",
}


def nv(c):
    return NAMA_VAR.get(c, c)


# ==================================================================
# FUNGSI BANTU
# ==================================================================
def bintang(p):
    if pd.isna(p):
        return "-"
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
    return chi2, p, np.sqrt(chi2 / tabel.values.sum() / (min(tabel.shape) - 1))


def zscore(s):
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd else s * 0


def rp(x, juta=False):
    if juta:
        return f"Rp{x / 1e6:,.1f} jt".replace(",", "#").replace(".", ",").replace("#", ".")
    return f"Rp{x:,.0f}".replace(",", ".")


def angka(x, d=0):
    return f"{x:,.{d}f}".replace(",", "#").replace(".", ",").replace("#", ".")


POSISI_TEKS = {"Point": "bottom center", "Janji Jiwa": "top center"}


def atur_label(fig, nama=None):
    fig.for_each_trace(lambda t: t.update(textposition=POSISI_TEKS.get(t.name, "top center")))


def beri_ruang(fig, x, y, px_=0.12, py=0.18):
    """Tambah ruang di tepi sumbu agar gelembung dan label tidak terpotong."""
    rx, ry = (x.max() - x.min()) or 1, (y.max() - y.min()) or 1
    fig.update_xaxes(range=[x.min() - rx * px_, x.max() + rx * px_])
    fig.update_yaxes(range=[y.min() - ry * py, y.max() + ry * py])


def warna_map(kategori):
    return {k: PALET[i % len(PALET)] for i, k in enumerate(sorted(kategori))}


def grafik(fig, tinggi=420, legend=True):
    fig.for_each_trace(lambda t: t.update(cliponaxis=False) if t.type in ("bar", "scatter") else None)
    atas = 95 if (fig.layout.annotations and fig.layout.title.text) else 55
    fig.update_layout(height=tinggi, margin=dict(l=10, r=45, t=atas, b=10), showlegend=legend)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def judul(teks, ket=None):
    st.markdown(f'<div class="judul-bagian">{teks}</div>', unsafe_allow_html=True)
    if ket:
        st.markdown(f'<div class="ket">{ket}</div>', unsafe_allow_html=True)


def tabel(df_, label="📋 Lihat tabel detail", fmt=None):
    """Tabel selalu disembunyikan di panel lipat agar halaman tetap bersih."""
    with st.expander(label):
        st.dataframe(df_.style.format(fmt) if fmt else df_, width="stretch")


def kpi(kolom, label, nilai, sub=""):
    kolom.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="nilai">{nilai}</div>'
                   f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def kartu(judul_, isi, warna=None):
    gaya = f' style="border-left-color:{warna}"' if warna else ""
    st.markdown(f'<div class="kartu"{gaya}><h4>{judul_}</h4>{isi}</div>', unsafe_allow_html=True)


def boxplot(data, x, y, pal, judul_, urut=None):
    fig = px.box(data, x=x, y=y, color=x, color_discrete_map=pal, points=False, title=judul_,
                 category_orders={x: urut} if urut else None, labels={x: "", y: nv(y)})
    fig.update_traces(marker_line_width=0, line_width=1.5)
    return fig


def heatmap(tabel_, judul_, skala=SKALA_URUT, fmt=".0f", tengah=None, teks=None, label_warna="%"):
    fig = px.imshow(tabel_, color_continuous_scale=skala, aspect="auto", title=judul_,
                    color_continuous_midpoint=tengah, labels={"color": label_warna, "x": "", "y": ""})
    if teks is not None:
        fig.update_traces(text=teks, texttemplate="%{text}")
    else:
        fig.update_traces(texttemplate="%{z:" + fmt + "}")
    fig.update_traces(xgap=3, ygap=3)
    fig.update_xaxes(side="bottom", tickangle=-20)
    return fig


# ==================================================================
# MUAT DAN PREPROCESSING DATA
# ==================================================================
@st.cache_data(show_spinner="Memuat dan membersihkan data...")
def muat_data(sumber):
    raw = pd.read_csv(sumber).rename(columns=NAMA_BARU)
    df = raw.drop_duplicates().reset_index(drop=True)
    for c in KATEGORI:
        df[c] = df[c].astype(str).str.strip()
        if c in LABEL:
            df[c] = df[c].replace(LABEL[c])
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


# ==================================================================
# SIDEBAR
# ==================================================================
with st.sidebar:
    st.markdown("## ☕ Coffee Chain Wars")
    st.caption("Dashboard analisis segmentasi konsumen dan positioning coffee shop baru.")
    upload = st.file_uploader("Upload CSV (opsional)", type="csv")

if upload is not None:
    sumber = upload
elif os.path.exists(DATA_FILE):
    sumber = DATA_FILE
else:
    st.info(f"Letakkan **{DATA_FILE}** di folder yang sama dengan app.py, atau upload file CSV lewat sidebar.")
    st.stop()

raw, df_all, terpotong, kota_padat = muat_data(sumber)

with st.sidebar:
    st.markdown("### 🔎 Filter")
    filter_ = {}
    for kol, lab in [("merek", "Merek"), ("format", "Format gerai"), ("segmen", "Segmen pelanggan"),
                     ("tipe_pasar", "Tipe pasar"), ("kota", "Kota")]:
        opsi = sorted(df_all[kol].unique())
        with st.expander(lab, expanded=False):
            filter_[kol] = st.multiselect(lab, opsi, default=opsi, placeholder="Pilih...", label_visibility="collapsed")
    df = df_all.copy()
    for kol, nilai in filter_.items():
        df = df[df[kol].isin(nilai)]
    st.markdown(f"**{angka(len(df))}** dari {angka(len(df_all))} gerai terpilih")
    st.caption("Catatan: data tampak diperkaya/disimulasikan, jadi hasil dibaca sebagai pola dalam dataset.")

if len(df) < 50:
    st.warning("Data setelah filter terlalu sedikit (< 50 gerai). Longgarkan filter di sidebar.")
    st.stop()

PAL = {c: warna_map(df_all[c].unique()) for c in
       ["segmen", "loyalitas", "format", "merek", "metode_pesan", "tipe_pasar"]}
PAL["kelas_kepadatan"] = {"Rendah (0-3)": "#7A9E7E", "Sedang (4-6)": "#E0A458", "Tinggi (7+)": "#C8553D"}

# ==================================================================
# HEADER + KPI
# ==================================================================
st.markdown("""
<div class="hero">
  <h1>☕ Segmentasi Konsumen & Positioning Coffee Shop Baru di Indonesia</h1>
  <p>Indonesia Retail Coffee Chain Wars 2026 · 5 merek · 16 kota · 5 format gerai · 5 segmen pelanggan</p>
</div>
""", unsafe_allow_html=True)

k = st.columns(6)
kpi(k[0], "Gerai", angka(len(df)), f"{df['kota'].nunique()} kota")
kpi(k[1], "Harga dasar", rp(df["harga"].mean()), "rata-rata per cangkir")
kpi(k[2], "Diskon", f"{angka(df['diskon'].mean(), 1)}%", "rata-rata voucher")
kpi(k[3], "Cangkir / hari", angka(df["cangkir"].mean()), "rata-rata per gerai")
kpi(k[4], "Omzet / hari", rp(df["omzet"].mean(), juta=True), "rata-rata per gerai")
kpi(k[5], "Margin", f"{angka(df['margin'].mean(), 1)}%", "operasional")
st.write("")

tab_ring, tab_seg, tab_pos, tab_reg, tab_eda, tab_data = st.tabs([
    "🏠 Ringkasan", "👥 Segmen Konsumen", "📍 Positioning & Persaingan",
    "📈 Regresi", "🔍 Eksplorasi Data", "📋 Data & Metode",
])

# ==================================================================
# TAB 1 — RINGKASAN
# ==================================================================
with tab_ring:
    c1, c2 = st.columns([1, 1.25], gap="large")
    with c1:
        judul("Komposisi segmen pelanggan")
        porsi = df["segmen"].value_counts(normalize=True).mul(100)
        fig = go.Figure(go.Pie(labels=porsi.index, values=porsi.values, hole=0.55, sort=False,
                               marker=dict(colors=[PAL["segmen"][s] for s in porsi.index],
                                           line=dict(color="white", width=2)),
                               textinfo="percent", texttemplate="%{percent:.1%}"))
        fig.update_layout(legend=dict(orientation="h", y=-0.1),
                          annotations=[dict(text="Segmen", showarrow=False, font_size=15)])
        grafik(fig, 400)
    with c2:
        judul("Peta positioning merek")
        mrk = df.groupby("merek").agg(harga=("harga", "mean"), diskon=("diskon", "mean"),
                                      cangkir=("cangkir", "mean"), margin=("margin", "mean"),
                                      rating=("rating", "mean")).reset_index()
        fig = px.scatter(mrk, x="harga", y="margin", size="cangkir", color="merek", text="merek",
                         color_discrete_map=PAL["merek"], size_max=58,
                         labels={"harga": "Harga dasar rata-rata (Rp)", "margin": "Margin (%)"},
                         hover_data={"diskon": ":.1f", "rating": ":.2f", "cangkir": ":.0f"})
        fig.update_traces(marker=dict(line=dict(color="white", width=2), opacity=0.9))
        atur_label(fig, mrk["merek"])
        beri_ruang(fig, mrk["harga"], mrk["margin"])
        fig.add_annotation(text="Ukuran gelembung = cangkir/hari", xref="paper", yref="paper", x=1, y=0,
                           showarrow=False, font=dict(size=11, color="#8A7563"), xanchor="right")
        grafik(fig, 400, legend=False)

    judul("Temuan utama", "Ringkasan dari notebook, dihitung pada data penuh (tanpa filter).")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("##### Tujuan 1 · Karakteristik segmen")
        kartu("💸 Sensitivitas harga adalah pembeda terkuat",
              "<p>Efek besar (ε² = <span class='angka'>0,35</span>). Mahasiswa paling sensitif (6,7), "
              "pekerja kantor paling tidak sensitif (4,4).</p>")
        kartu("🏪 Tiap segmen punya format gerai favorit",
              "<p>Pekerja kantor → lobi kantor, mahasiswa → ruko & kiosk mal, kurir → cloud kitchen, "
              "komuter → drive-thru (Cramér's V = <span class='angka'>0,29</span>).</p>")
        kartu("🔁 Pemicu pindah merek berbeda",
              "<p>Kurir, komuter, dan keluarga pindah karena <b>pesaing lebih murah</b>; "
              "mahasiswa dan pekerja kantor karena rasa tidak konsisten, fasilitas, dan antrean.</p>")
        kartu("🎟️ Loyalitas terkait merek, bukan segmen",
              "<p>Pencari promo: diskon <span class='angka'>38,6%</span>, margin 24,0%. "
              "Loyalis: diskon 9,8%, margin <span class='angka'>36,5%</span>.</p>")
    with c2:
        st.markdown("##### Tujuan 2 · Rekomendasi positioning")
        kartu("✅ Pekerja kantor di lobi kantor (pasar longgar)",
              "<p>Volume tertinggi (688 cangkir/hari), segmen terbesar, paling tidak sensitif harga. "
              "Bersaing lewat kualitas dan konsistensi rasa, bukan diskon.</p>", POSITIF)
        kartu("✅ Format ramping: cloud kitchen / drive-thru",
              "<p>Margin tertinggi (32-35%) dan kanibalisasi terendah, tapi volume lebih kecil. "
              "Harga harus kompetitif.</p>", POSITIF)
        kartu("⛔ Hindari kiosk mal di pasar padat",
              "<p>Margin terendah (25,4%), kanibalisasi tertinggi, skor peluang terburuk (−3,99).</p>", NEGATIF)
        kartu("💡 Celah pasar: harga menengah, rating tinggi",
              "<p>Harga ± Rp19-22 ribu dengan rating > 4,5 dan diskon sedang belum diisi merek mana pun. "
              "Pasar sudah terkonsentrasi (Tomoro 41-47%), jadi masuk lewat diferensiasi.</p>", KOPI["emas"])

# ==================================================================
# TAB 2 — SEGMEN KONSUMEN
# ==================================================================
with tab_seg:
    # ---- Persona ----
    judul("Persona tiap segmen", "Profil singkat: porsi, sensitivitas harga, format dominan, dan pemicu pindah merek.")

    def dominan(seri):
        f = seri.value_counts(normalize=True)
        return f.index[0], f.iloc[0] * 100

    persona = []
    for s, g in df.groupby("segmen"):
        fmt_, pf = dominan(g["format"])
        pem, pp = dominan(g["pemicu_pindah"])
        persona.append(dict(segmen=s, porsi=len(g) / len(df) * 100, sensitivitas=g["sensitivitas"].mean(),
                            cangkir=g["cangkir"].mean(), margin=g["margin"].mean(),
                            durasi_median=g["durasi"].median(), format=fmt_, pf=pf, pemicu=pem, pp=pp))
    persona = pd.DataFrame(persona).sort_values("porsi", ascending=False)
    kol = st.columns(len(persona))
    for c, (_, r) in zip(kol, persona.iterrows()):
        with c:
            kartu(r["segmen"],
                  f"<p><span class='angka'>{angka(r['porsi'], 1)}%</span> pelanggan</p>"
                  f"<p>Sensitivitas harga: <b>{angka(r['sensitivitas'], 1)}</b>/10</p>"
                  f"<p>Format: <b>{r['format']}</b> ({r['pf']:.0f}%)</p>"
                  f"<p>Pemicu pindah: <b>{r['pemicu'].replace('-', ' ')}</b> ({r['pp']:.0f}%)</p>",
                  PAL["segmen"][r["segmen"]])
    tabel(persona.set_index("segmen"), fmt={"porsi": "{:.1f}", "sensitivitas": "{:.2f}", "cangkir": "{:.0f}",
                                            "margin": "{:.1f}", "durasi_median": "{:.0f}", "pf": "{:.0f}", "pp": "{:.0f}"})

    # ---- Pembeda segmen ----
    judul("Apa yang membedakan segmen?",
          "Makin panjang batang, makin kuat variabel itu membedakan segmen. "
          "Numerik: ε² (Kruskal-Wallis); kategorik: Cramér's V (chi-square).")
    uji_num = []
    for c in NUM:
        h, p, e2 = uji_kruskal(df, c, "segmen")
        uji_num.append({"variabel": nv(c), "H": h, "p_value": p, "epsilon2": e2, "sig": bintang(p)})
    uji_num = pd.DataFrame(uji_num).set_index("variabel").sort_values("epsilon2")
    uji_kat = []
    for c in ["format", "metode_pesan", "fasilitas", "biji", "merek", "loyalitas", "pemicu_pindah", "tipe_pasar"]:
        chi2, p, v = uji_chi2(df, "segmen", c)
        uji_kat.append({"variabel": nv(c), "chi2": chi2, "p_value": p, "cramers_v": v, "sig": bintang(p)})
    uji_kat = pd.DataFrame(uji_kat).set_index("variabel").sort_values("cramers_v")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        warna_b = [KOPI["karamel"] if v >= 0.06 else KOPI["latte"] if v >= 0.01 else NETRAL for v in uji_num["epsilon2"]]
        fig = go.Figure(go.Bar(x=uji_num["epsilon2"], y=uji_num.index, orientation="h", marker_color=warna_b,
                               text=uji_num["epsilon2"].map(lambda v: f"{v:.3f}"), textposition="outside"))
        fig.update_layout(title="Variabel numerik (ε²)", xaxis_title="ε²  (> 0,14 = efek besar)")
        grafik(fig, 380, legend=False)
    with c2:
        warna_b = [KOPI["teal"] if v >= 0.10 else "#9DC1C6" if v >= 0.05 else NETRAL for v in uji_kat["cramers_v"]]
        fig = go.Figure(go.Bar(x=uji_kat["cramers_v"], y=uji_kat.index, orientation="h", marker_color=warna_b,
                               text=uji_kat["cramers_v"].map(lambda v: f"{v:.3f}"), textposition="outside"))
        fig.update_layout(title="Variabel kategorik (Cramér's V)", xaxis_title="Cramér's V  (> 0,30 = kuat)")
        grafik(fig, 380, legend=False)
    with st.expander("📋 Lihat tabel uji statistik"):
        a, b = st.columns(2)
        a.dataframe(uji_num.sort_values("epsilon2", ascending=False)
                    .style.format({"H": "{:,.1f}", "p_value": "{:.2e}", "epsilon2": "{:.3f}"}), width="stretch")
        b.dataframe(uji_kat.sort_values("cramers_v", ascending=False)
                    .style.format({"chi2": "{:,.1f}", "p_value": "{:.2e}", "cramers_v": "{:.3f}"}), width="stretch")

    # ---- Profil & sebaran ----
    judul("Profil rata-rata tiap segmen", "Warna menunjukkan posisi relatif antar segmen (oranye = lebih tinggi, teal = lebih rendah); angka = rata-rata asli.")
    profil = df.groupby("segmen")[NUM].mean()
    profil["harga"] = profil["harga"] / 1000
    NAMA_VAR_P = {**NAMA_VAR, "harga": "Harga (ribu Rp)"}
    profil = profil.rename(columns=lambda c: NAMA_VAR_P.get(c, c))
    fig = heatmap(profil.apply(zscore), "", skala=SKALA_DIV, tengah=0,
                  teks=profil.round(1).values, label_warna="z")
    grafik(fig, 330)
    tabel(profil, fmt="{:,.2f}")

    c1, c2 = st.columns([1, 2.4])
    with c1:
        st.write("")
        var_seg = st.radio("Bandingkan sebaran variabel", ["sensitivitas", "cangkir", "margin", "kanibalisasi", "durasi"],
                           format_func=nv)
    with c2:
        grafik(boxplot(df, "segmen", var_seg, PAL["segmen"], f"{nv(var_seg)} per segmen"), 400, legend=False)

    # ---- Preferensi kategorik ----
    judul("Preferensi tiap segmen", "Tiap baris = 100%. Pilih variabel untuk melihat distribusinya.")
    var_kat = st.segmented_control("Variabel", ["format", "pemicu_pindah", "metode_pesan", "loyalitas", "merek"],
                                   default="format", format_func=nv, label_visibility="collapsed") or "format"
    persen = pd.crosstab(df["segmen"], df[var_kat], normalize="index") * 100
    persen.columns = [c.replace("-", " ") for c in persen.columns]
    grafik(heatmap(persen, ""), 360)

    # ---- Durasi ----
    judul("Durasi nongkrong", "Hanya pelanggan dine-in yang menetap lebih dari 30 menit.")
    c1, c2 = st.columns([1, 1.6], gap="large")
    with c1:
        lama = (df["durasi"] > 30).groupby(df["metode_pesan"]).mean().mul(100).sort_values()
        fig = go.Figure(go.Bar(x=lama.values, y=lama.index, orientation="h",
                               marker_color=[PAL["metode_pesan"][m] for m in lama.index],
                               text=[f"{v:.1f}%" for v in lama.values], textposition="outside"))
        fig.update_layout(title="% pelanggan nongkrong > 30 menit", xaxis_range=[0, max(lama.max() * 1.25, 1)])
        grafik(fig, 340, legend=False)
    with c2:
        dine_in = df[df["metode_pesan"] == "Dine-in"]
        if len(dine_in) > 10:
            h, p, e2 = uji_kruskal(dine_in, "durasi", "segmen")
            grafik(boxplot(dine_in, "segmen", "durasi", PAL["segmen"],
                           f"Durasi pelanggan dine-in per segmen (ε² = {e2:.3f})"), 340, legend=False)

    # ---- Loyalitas ----
    judul("Dimensi loyalitas", "Loyalitas lebih terkait merek dan pemicu pindah daripada segmen.")
    loy = df.groupby("loyalitas")[["sensitivitas", "diskon", "margin", "cangkir", "rating"]].mean()
    fig = make_subplots(rows=1, cols=4, subplot_titles=[nv(c) for c in ["sensitivitas", "diskon", "margin", "rating"]])
    for i, c in enumerate(["sensitivitas", "diskon", "margin", "rating"]):
        fig.add_bar(x=loy.index, y=loy[c], row=1, col=i + 1, marker_color=[PAL["loyalitas"][l] for l in loy.index],
                    text=loy[c].round(1), textposition="outside", showlegend=False)
        fig.update_yaxes(range=[0, loy[c].max() * 1.2], row=1, col=i + 1)
    fig.update_xaxes(tickangle=-30, tickfont_size=11)
    grafik(fig, 380, legend=False)
    rows = []
    for c in ["pemicu_pindah", "merek", "format", "segmen"]:
        _, p, v = uji_chi2(df, "loyalitas", c)
        rows.append({"loyalitas ×": nv(c), "Cramér's V": v, "sig": bintang(p)})
    with st.expander("📋 Lihat tabel loyalitas"):
        a, b = st.columns([1.5, 1])
        a.dataframe(loy.style.format("{:.2f}"), width="stretch")
        b.dataframe(pd.DataFrame(rows).set_index("loyalitas ×").style.format({"Cramér's V": "{:.3f}"}), width="stretch")

    # ---- K-Means ----
    judul("Klaster perilaku (K-Means)",
          "Apakah perilaku belanja membentuk kelompok alami yang sama dengan segmen? (fitur: sensitivitas, durasi, diskon, harga, cangkir, rating)")
    FITUR = ["sensitivitas", "log_durasi", "diskon", "harga", "cangkir", "rating"]

    @st.cache_data(show_spinner="Menghitung K-Means...")
    def hitung_kmeans(data):
        X = StandardScaler().fit_transform(data[FITUR])
        idx = np.random.RandomState(42).choice(len(X), size=min(5000, len(X)), replace=False)
        hasil = []
        for k_ in range(2, 9):
            km = KMeans(n_clusters=k_, n_init=10, random_state=42).fit(X)
            hasil.append((k_, km.inertia_, silhouette_score(X[idx], km.labels_[idx])))
        return X, pd.DataFrame(hasil, columns=["k", "inertia", "silhouette"]), PCA(n_components=2, random_state=42).fit_transform(X)

    X, hasil_k, pc = hitung_kmeans(df[FITUR])
    k_terbaik = int(hasil_k.loc[hasil_k["silhouette"].idxmax(), "k"])
    c1, c2 = st.columns([1, 3])
    with c1:
        K = st.slider("Jumlah klaster (k)", 2, 8, k_terbaik, help=f"Silhouette tertinggi pada k = {k_terbaik}")
        label = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(X)
        dk = df.assign(klaster="Klaster " + (label + 1).astype(str))
        kpi(st, "Silhouette", f"{hasil_k.set_index('k').loc[K, 'silhouette']:.3f}", "kualitas pemisahan klaster")
        st.write("")
        kpi(st, "ARI klaster vs segmen", f"{adjusted_rand_score(dk['segmen'], dk['klaster']):.3f}",
            "0 = tidak sejalan · 1 = identik")
    with c2:
        idx = np.arange(0, len(dk), 3)
        fig = px.scatter(x=pc[idx, 0], y=pc[idx, 1], color=dk["klaster"].values[idx], opacity=0.55,
                         color_discrete_sequence=PALET, title="Sebaran klaster (dua komponen utama PCA)",
                         labels={"x": "PC1", "y": "PC2", "color": ""},
                         category_orders={"color": sorted(dk["klaster"].unique())})
        fig.update_traces(marker_size=4)
        fig.update_layout(legend=dict(orientation="h", y=1.08, x=1, xanchor="right"))
        grafik(fig, 400)
    c1, c2 = st.columns(2, gap="large")
    profil_k = dk.groupby("klaster")[["sensitivitas", "durasi", "diskon", "harga", "cangkir", "rating"]].mean()
    with c1:
        grafik(heatmap(profil_k.apply(zscore).rename(columns=nv), "Profil rata-rata tiap klaster", skala=SKALA_DIV,
                       tengah=0, teks=profil_k.round(1).values, label_warna="z"), 340)
    with c2:
        grafik(heatmap(pd.crosstab(dk["klaster"], dk["segmen"], normalize="index") * 100,
                       "Komposisi segmen dalam tiap klaster (%)"), 340)
    with st.expander("📋 Lihat elbow, silhouette, dan tabel klaster"):
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_scatter(x=hasil_k["k"], y=hasil_k["inertia"], name="Inertia (elbow)", line_color=KOPI["kopi"])
        fig.add_scatter(x=hasil_k["k"], y=hasil_k["silhouette"], name="Silhouette", line_color=KOPI["terakota"],
                        secondary_y=True)
        fig.update_layout(title="Pemilihan k", xaxis_title="k")
        grafik(fig, 320)
        pk = profil_k.copy()
        pk.insert(0, "porsi_%", dk["klaster"].value_counts(normalize=True).sort_index() * 100)
        st.dataframe(pk.style.format("{:,.2f}"), width="stretch")

# ==================================================================
# TAB 3 — POSITIONING & PERSAINGAN
# ==================================================================
with tab_pos:
    merek = df.groupby("merek").agg(
        n=("id", "size"), harga=("harga", "mean"), diskon=("diskon", "mean"), cangkir=("cangkir", "mean"),
        margin=("margin", "mean"), rating=("rating", "mean"), kanibalisasi=("kanibalisasi", "mean"),
        pesaing=("pesaing", "mean"), omzet=("omzet", "mean"), sensitivitas=("sensitivitas", "mean"),
    ).reset_index()

    def peta(x, y, ukuran, judul_):
        fig = px.scatter(merek, x=x, y=y, size=ukuran, color="merek", text="merek", color_discrete_map=PAL["merek"],
                         size_max=55, title=judul_, labels={x: nv(x), y: nv(y)}, hover_data={"rating": ":.2f", "n": True})
        fig.update_traces(marker=dict(line=dict(color="white", width=2), opacity=0.9))
        atur_label(fig, merek["merek"])
        beri_ruang(fig, merek[x], merek[y])
        fig.add_vline(merek[x].mean(), line_dash="dot", line_color=KOPI["abu"])
        fig.add_hline(merek[y].mean(), line_dash="dot", line_color=KOPI["abu"])
        return fig

    judul("Peta positioning merek", "Garis titik-titik = rata-rata antar merek. Kuadran kosong menunjukkan celah pasar.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        grafik(peta("harga", "diskon", "cangkir", "Harga vs diskon  ·  ukuran = cangkir/hari"), 430, legend=False)
    with c2:
        grafik(peta("harga", "rating", "cangkir", "Harga vs rating  ·  ukuran = cangkir/hari"), 430, legend=False)
    tabel(merek.set_index("merek"), fmt="{:,.2f}")

    # ---- Persaingan ----
    judul("Dampak kepadatan pesaing",
          "Kepadatan pesaing terutama menaikkan risiko kanibalisasi, sementara volume dan margin hampir tidak berubah.")
    indikator = ["cangkir", "margin", "kanibalisasi", "omzet"]
    rho = {c: stats.spearmanr(df["pesaing"], df[c]) for c in indikator}
    kol = st.columns(4)
    for c, ind in zip(kol, indikator):
        r_, p_ = rho[ind]
        kpi(c, f"ρ pesaing × {nv(ind)}", f"{r_:+.2f}", "korelasi kuat" if abs(r_) >= 0.5 else
            "korelasi lemah" if abs(r_) >= 0.1 else "hampir tidak berkorelasi")
    st.write("")
    urut_kp = ["Rendah (0-3)", "Sedang (4-6)", "Tinggi (7+)"]
    rata_kp = df.groupby("kelas_kepadatan")[indikator].mean().reindex(urut_kp).dropna()
    fig = make_subplots(rows=1, cols=4, subplot_titles=[nv(c) for c in indikator])
    for i, c in enumerate(indikator):
        fig.add_bar(x=rata_kp.index, y=rata_kp[c], row=1, col=i + 1, showlegend=False,
                    marker_color=[PAL["kelas_kepadatan"][x] for x in rata_kp.index])
    fig.update_layout(title="Rata-rata menurut kelas kepadatan pesaing")
    grafik(fig, 360, legend=False)

    # ---- Konsentrasi pasar ----
    judul("Konsentrasi pasar per kota",
          "HHI berbasis cangkir terjual. > 2.500 = terkonsentrasi. Kota dengan < 100 gerai ditandai abu-abu (sampel kecil).")
    volume = df.groupby(["kota", "merek"])["cangkir"].sum().unstack(fill_value=0)
    pangsa = volume.div(volume.sum(axis=1), axis=0)
    kota = pd.DataFrame({
        "n_gerai": df.groupby("kota").size(), "pesaing": df.groupby("kota")["pesaing"].mean(),
        "kanibalisasi": df.groupby("kota")["kanibalisasi"].mean(), "cangkir": df.groupby("kota")["cangkir"].mean(),
        "margin": df.groupby("kota")["margin"].mean(), "HHI": (pangsa ** 2).sum(axis=1) * 10000,
        "merek_dominan": pangsa.idxmax(axis=1), "pangsa_dominan_%": pangsa.max(axis=1) * 100,
    }).sort_values("HHI")
    c1, c2 = st.columns([1, 1.5], gap="large")
    with c1:
        fig = go.Figure(go.Bar(x=kota["HHI"], y=kota.index, orientation="h",
                               marker_color=[NETRAL if n < 100 else KOPI["kopi"] for n in kota["n_gerai"]],
                               text=kota["HHI"].round(0).astype(int), textposition="inside"))
        fig.add_vline(2500, line_dash="dash", line_color=KOPI["terakota"],
                      annotation_text="2.500", annotation_position="top")
        fig.update_layout(title="HHI per kota")
        grafik(fig, 540, legend=False)
    with c2:
        grafik(heatmap(pangsa.loc[kota.index] * 100, "Pangsa pasar merek per kota (%)"), 540)
    tabel(kota, fmt={c: "{:,.2f}" for c in kota.columns if c not in ["merek_dominan", "n_gerai"]})

    # ---- Format gerai ----
    judul("Kinerja format gerai", "Ada trade-off: format bervolume tinggi cenderung bermargin rendah, dan sebaliknya.")
    format_gerai = df.groupby("format").agg(
        n=("id", "size"), cangkir=("cangkir", "mean"), omzet=("omzet", "mean"), margin=("margin", "mean"),
        kanibalisasi=("kanibalisasi", "mean"), pesaing=("pesaing", "mean"), harga=("harga", "mean"),
        diskon=("diskon", "mean"), rating=("rating", "mean"),
    ).reset_index()
    c1, c2 = st.columns([1.1, 1], gap="large")
    with c1:
        fig = px.scatter(format_gerai, x="cangkir", y="margin", size="n", color="format", text="format",
                         color_discrete_map=PAL["format"], size_max=55, title="Volume vs margin  ·  ukuran = jumlah gerai",
                         labels={"cangkir": "Cangkir/hari", "margin": "Margin (%)"})
        fig.update_traces(textposition="top center", marker=dict(line=dict(color="white", width=2), opacity=0.9))
        beri_ruang(fig, format_gerai["cangkir"], format_gerai["margin"])
        grafik(fig, 420, legend=False)
    with c2:
        grafik(heatmap(pd.crosstab(df["segmen"], df["format"], normalize="columns") * 100,
                       "Komposisi segmen di tiap format (tiap kolom = 100%)"), 420)
    tabel(format_gerai.set_index("format"), fmt="{:,.2f}")

    # ---- Matriks peluang ----
    judul("Matriks peluang pasar",
          "Skor = omzet + margin − pesaing − kanibalisasi (semua dalam z-score). Hijau = peluang menarik. "
          "Atur bobot sesuai strategi usaha.")
    with st.expander("⚙️ Atur bobot skor peluang"):
        b = st.columns(4)
        w = [b[0].slider("Omzet", 0.0, 2.0, 1.0, 0.1), b[1].slider("Margin", 0.0, 2.0, 1.0, 0.1),
             b[2].slider("Pesaing", 0.0, 2.0, 1.0, 0.1), b[3].slider("Kanibalisasi", 0.0, 2.0, 1.0, 0.1)]
    sel = df.groupby(["format", "tipe_pasar"]).agg(
        n=("id", "size"), omzet=("omzet", "mean"), margin=("margin", "mean"),
        pesaing=("pesaing", "mean"), kanibalisasi=("kanibalisasi", "mean"), cangkir=("cangkir", "mean"),
    )
    sel = sel[sel["n"] >= 30].copy()
    if len(sel) >= 2:
        sel["skor_peluang"] = (w[0] * zscore(sel["omzet"]) + w[1] * zscore(sel["margin"])
                               - w[2] * zscore(sel["pesaing"]) - w[3] * zscore(sel["kanibalisasi"]))
        sel = sel.sort_values("skor_peluang", ascending=False)
        c1, c2 = st.columns([1, 1.2], gap="large")
        with c1:
            grafik(heatmap(sel["skor_peluang"].unstack("tipe_pasar"), "Skor peluang: format × tipe pasar",
                           skala=SKALA_PELUANG, tengah=0, fmt=".2f", label_warna="skor"), 400)
        with c2:
            urut = sel["skor_peluang"].sort_values()
            fig = go.Figure(go.Bar(x=urut.values, y=[f"{f} · {t}" for f, t in urut.index], orientation="h",
                                   marker_color=[POSITIF if v > 0 else NEGATIF for v in urut.values],
                                   text=[f"{v:+.2f}" for v in urut.values], textposition="outside"))
            fig.add_vline(0, line_color=KOPI["espresso"], line_width=1)
            fig.update_layout(title="Peringkat skor peluang")
            grafik(fig, 400, legend=False)
        tabel(sel, fmt="{:,.2f}")
    else:
        st.info("Kombinasi format × tipe pasar dengan n ≥ 30 terlalu sedikit untuk dibandingkan.")

# ==================================================================
# TAB 4 — REGRESI
# ==================================================================
with tab_reg:
    judul("Faktor yang berhubungan dengan volume dan margin",
          "Regresi OLS dengan galat baku robust (HC3). Titik berwarna = signifikan pada 5%; garis = selang kepercayaan 95%. "
          "Kategori dibandingkan dengan kategori acuan (pertama menurut abjad).")

    @st.cache_data(show_spinner="Menghitung regresi...")
    def hitung_regresi(data):
        numerik = ["harga_ribu", "diskon", "pesaing", "rating", "log_durasi", "sensitivitas", "kanibalisasi"]
        kategorik = [c for c in ["merek", "format", "segmen", "metode_pesan", "fasilitas", "biji"] if data[c].nunique() > 1]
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
        pilih_model = st.segmented_control("Model", list(regresi), default=list(regresi)[0],
                                           label_visibility="collapsed") or list(regresi)[0]
        t, r2, r2a, n = regresi[pilih_model]
        kol = st.columns(4)
        kpi(kol[0], "R²", f"{r2:.3f}", "variasi yang dijelaskan")
        kpi(kol[1], "Adj. R²", f"{r2a:.3f}")
        kpi(kol[2], "Observasi", angka(n))
        kpi(kol[3], "Koefisien signifikan", f"{(t['p_value'] < 0.05).sum()} / {len(t)}", "p < 0,05")
        st.write("")
        hanya_sig = st.toggle("Tampilkan hanya koefisien signifikan", value=True)
        tt = (t[t["p_value"] < 0.05] if hanya_sig else t).sort_values("koef")
        warna_t = [(POSITIF if k_ > 0 else NEGATIF) if s != "ns" else NETRAL for k_, s in zip(tt["koef"], tt["sig"])]
        fig = go.Figure(go.Scatter(
            x=tt["koef"], y=tt.index, mode="markers", marker=dict(color=warna_t, size=10, line=dict(color="white", width=1)),
            error_x=dict(type="data", symmetric=False, array=tt["atas"] - tt["koef"],
                         arrayminus=tt["koef"] - tt["bawah"], color="#C9BFB5", thickness=1.5),
            hovertemplate="%{y}<br>koef = %{x:.4f}<extra></extra>"))
        fig.add_vline(0, line_color=KOPI["espresso"], line_width=1)
        fig.update_layout(title=pilih_model, yaxis_tickfont_size=11)
        grafik(fig, max(420, 24 * len(tt)), legend=False)
        if pilih_model.startswith("Volume"):
            st.caption("Model volume memakai log cangkir: koefisien 0,10 ≈ +10% volume.")
        tabel(t.sort_values("p_value")[["koef", "std_err", "p_value", "bawah", "atas", "sig"]],
              fmt={"koef": "{:.4f}", "std_err": "{:.4f}", "p_value": "{:.2e}", "bawah": "{:.4f}", "atas": "{:.4f}"})
    except Exception as e:
        st.error(f"Regresi tidak dapat dihitung untuk data terfilter ini: {e}")

# ==================================================================
# TAB 5 — EKSPLORASI DATA
# ==================================================================
with tab_eda:
    judul("Sebaran variabel")
    c1, c2 = st.columns([1, 3])
    with c1:
        var = st.selectbox("Variabel", NUM + TURUNAN, index=NUM.index("cangkir"), format_func=nv)
        kpi(st, "Median", angka(df[var].median(), 1))
        st.write("")
        kpi(st, "Skewness", f"{df[var].skew():.2f}", "|skew| > 1 = sangat miring")
    with c2:
        fig = px.histogram(df, x=var, nbins=50, marginal="box", color_discrete_sequence=[KOPI["karamel"]],
                           labels={var: nv(var)}, title=f"Distribusi {nv(var)}")
        fig.update_traces(marker_line_color="white", marker_line_width=0.5)
        fig.add_vline(df[var].median(), line_dash="dash", line_color=KOPI["espresso"])
        grafik(fig, 400, legend=False)

    judul("Hubungan antar variabel")
    c1, c2 = st.columns([1.15, 1], gap="large")
    with c1:
        kor = df[NUM + TURUNAN].corr(method="spearman")
        kor.index = kor.columns = [nv(c) for c in kor.columns]
        fig = heatmap(kor, "Korelasi Spearman", skala=SKALA_DIV, tengah=0, fmt=".2f", label_warna="ρ")
        fig.update_traces(textfont_size=9)
        fig.update_xaxes(tickangle=-45)
        grafik(fig, 560)
    with c2:
        a, b = st.columns(2)
        x = a.selectbox("Sumbu X", NUM, index=NUM.index("harga"), format_func=nv)
        y = b.selectbox("Sumbu Y", NUM, index=NUM.index("cangkir"), format_func=nv)
        contoh = df.sample(min(3000, len(df)), random_state=1)
        r_ = stats.spearmanr(df[x], df[y])[0]
        fig = px.scatter(contoh, x=x, y=y, opacity=0.35, trendline="ols", color_discrete_sequence=[KOPI["teal"]],
                         trendline_color_override=KOPI["terakota"], labels={x: nv(x), y: nv(y)},
                         title=f"{nv(x)} vs {nv(y)}  ·  ρ = {r_:.2f}")
        fig.update_traces(marker_size=4)
        grafik(fig, 470, legend=False)

    judul("Perbandingan antar kelompok")
    kel = st.segmented_control("Kelompokkan menurut", ["merek", "format", "segmen", "tipe_pasar"], default="merek",
                               format_func=nv, label_visibility="collapsed") or "merek"
    ukur = ["harga", "diskon", "cangkir", "margin", "kanibalisasi", "rating"]
    rata = df.groupby(kel)[ukur].mean()
    pal_kel = PAL.get(kel, warna_map(rata.index))
    fig = make_subplots(rows=2, cols=3, subplot_titles=[nv(c) for c in ukur], vertical_spacing=0.2)
    for i, c in enumerate(ukur):
        fig.add_bar(x=rata.index, y=rata[c], row=i // 3 + 1, col=i % 3 + 1, showlegend=False,
                    marker_color=[pal_kel.get(v, KOPI["kopi"]) for v in rata.index])
    fig.update_xaxes(tickangle=-25, tickfont_size=10)
    grafik(fig, 600, legend=False)
    tabel(rata, fmt="{:,.2f}")

    judul("Frekuensi variabel kategorik")
    kat = st.selectbox("Variabel kategorik", KATEGORI + ["tipe_pasar"], format_func=nv)
    frek = df[kat].value_counts().sort_values()
    fig = go.Figure(go.Bar(x=frek.values, y=[str(i).replace("-", " ") for i in frek.index], orientation="h",
                           marker_color=KOPI["karamel"], text=[f"{v / len(df) * 100:.1f}%" for v in frek.values],
                           textposition="outside"))
    grafik(fig, max(300, 32 * len(frek)), legend=False)

# ==================================================================
# TAB 6 — DATA & METODE
# ==================================================================
with tab_data:
    judul("Kualitas data dan preprocessing")
    kol = st.columns(4)
    kpi(kol[0], "Total baris", angka(len(raw)))
    kpi(kol[1], "Sel kosong", angka(raw.isna().sum().sum()))
    kpi(kol[2], "Baris duplikat", angka(raw.duplicated().sum()))
    kpi(kol[3], "Nilai di-winsorize", angka(sum(terpotong.values())), ", ".join(terpotong) or "-")
    st.write("")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        kartu("Langkah preprocessing",
              "<ol style='margin:0;padding-left:18px'>"
              "<li>Cek sel kosong, duplikat, dan nilai di luar rentang logis</li>"
              "<li>Winsorizing 1%-99% untuk variabel dengan |skewness| > 1</li>"
              "<li>Fitur baru: tipe_pasar, kelas_kepadatan, harga_ribu, log_cangkir, log_durasi</li>"
              "<li>Kolom turunan (omzet, harga bersih, dll.) tidak dipakai sebagai prediktor</li></ol>")
    with c2:
        kartu("Pasar padat (rata-rata pesaing ≥ 5 per 500 m)", f"<p>{', '.join(kota_padat)}</p>")
        kartu("Catatan kehati-hatian",
              "<p>Pola yang sangat rapi dan kolom narasi per baris menunjukkan data diperkaya/disimulasikan. "
              "Hasil dibaca sebagai pola dalam dataset, bukan bukti perilaku pasar sebenarnya.</p>", KOPI["emas"])

    deskripsi = {
        "id": "ID unik gerai/transaksi", "merek": "Merek jaringan coffee chain", "kota": "Kota lokasi gerai",
        "format": "Format gerai", "pesaing": "Jumlah gerai pesaing dalam radius 500 m",
        "harga": "Harga dasar per cangkir (Rp)", "diskon": "Besar diskon/voucher (%)",
        "metode_pesan": "Metode pemesanan utama", "cangkir": "Jumlah cangkir terjual per hari",
        "rating": "Rating ulasan pelanggan (3-5)", "biji": "Jenis biji kopi", "fasilitas": "Fasilitas gerai",
        "segmen": "Segmen pelanggan utama", "durasi": "Rata-rata durasi nongkrong (menit)",
        "harga_bersih": "Turunan: harga x (1 - diskon/100)", "omzet": "Turunan: harga bersih x cangkir",
        "omzet_per_pesaing": "Turunan: omzet / (pesaing + 1)", "rasio_harga": "Turunan: rasio daya saing harga",
        "rasio_durasi": "Turunan: rasio durasi terhadap belanja", "kanibalisasi": "Indeks risiko kanibalisasi (0-10)",
        "sensitivitas": "Skor sensitivitas harga (0-10)", "margin": "Estimasi margin operasional (%)",
        "loyalitas": "Tingkat loyalitas pada merek", "pemicu_pindah": "Pemicu utama pindah merek",
        "skor_keyakinan": "Skor keyakinan data",
    }
    asli = {v: k_ for k_, v in NAMA_BARU.items()}
    kamus = pd.DataFrame({"nama_asli": pd.Series(asli), "tipe": raw.dtypes.astype(str), "jumlah_unik": raw.nunique(),
                          "kosong": raw.isna().sum(), "deskripsi": pd.Series(deskripsi)}).loc[raw.columns]
    tabel(kamus, "📖 Kamus data")
    desc = df[NUM + TURUNAN].describe().T
    desc["skewness"] = df[NUM + TURUNAN].skew()
    tabel(desc, "📊 Statistik deskriptif (data terfilter)", fmt="{:,.2f}")
    tabel(pd.Series({
        "harga_bersih = harga x (1 - diskon/100)": (raw["harga"] * (1 - raw["diskon"] / 100) - raw["harga_bersih"]).abs().max(),
        "omzet = harga_bersih x cangkir": (raw["harga_bersih"] * raw["cangkir"] - raw["omzet"]).abs().max(),
        "omzet_per_pesaing = omzet / (pesaing + 1)": (raw["omzet"] / (raw["pesaing"] + 1) - raw["omzet_per_pesaing"]).abs().max(),
    }, name="selisih_maksimum").to_frame(), "✔️ Validasi kolom turunan")
    with st.expander("🗂️ Sampel data (200 baris pertama)"):
        st.dataframe(df.head(200), width="stretch")
    st.download_button("⬇️ Unduh data bersih (terfilter)", df.to_csv(index=False).encode(),
                       "coffee_chain_wars_clean.csv", "text/csv")
