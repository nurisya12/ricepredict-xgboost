
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path

from model_loader import muat_model
from layanan_prediksi import (
    muat_contoh,
    muat_evaluasi,
    prediksi_bulan_berikutnya,
    pemeriksaan_model,
)
from validasi import ValidasiError

# =========================================================
# 1. KONFIGURASI APLIKASI
# =========================================================

st.set_page_config(
    page_title="RicePredict | XGBoost",
    page_icon="🌾",
    layout="wide",
)

# =========================================================
# 2. MEMUAT CSS
# =========================================================

def muat_css():
    css_path = Path(__file__).parent / "assets" / "css" / "style_streamlit.css"

    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as file:
            st.markdown(
                f"<style>{file.read()}</style>",
                unsafe_allow_html=True,
            )
    else:
        st.warning("File CSS tidak ditemukan. Periksa folder assets/css.")

muat_css()

# =========================================================
# 3. MEMUAT MODEL DAN DATA
# =========================================================

@st.cache_resource
def ambil_model():
    return muat_model()

@st.cache_data
def ambil_evaluasi():
    return muat_evaluasi()

@st.cache_data
def ambil_data_historis():
    file_excel = (
        Path(__file__).parent
        / "data"
        / "Hasil_XGBoost_Pontianak.xlsx"
    )

    if not file_excel.exists():
        raise FileNotFoundError(
            "File Hasil_XGBoost_Pontianak.xlsx tidak ditemukan "
            "di folder data."
        )

    df = pd.read_excel(
        file_excel,
        sheet_name="Data_Asli",
    )

    df["Tanggal"] = pd.to_datetime(df["Tanggal"])
    df["Harga"] = pd.to_numeric(df["Harga"], errors="raise")

    df = df.sort_values("Tanggal").reset_index(drop=True)

    return df

@st.cache_data
def ambil_prediksi_januari():
    file_excel = (
        Path(__file__).parent
        / "data"
        / "Hasil_XGBoost_Pontianak.xlsx"
    )

    df = pd.read_excel(
        file_excel,
        sheet_name="Prediksi_Jan2027",
    )

    return df.iloc[0]

try:
    model = ambil_model()
    evaluasi = ambil_evaluasi()
    data_historis = ambil_data_historis()
    prediksi_jan2027 = ambil_prediksi_januari()

except Exception as e:
    st.error(f"Gagal memuat data aplikasi: {e}")
    st.stop()

pembagian = evaluasi["pembagian"]
metrik = evaluasi["metrik_testing"]

harga_prediksi_2027 = float(
    prediksi_jan2027["Prediksi_Harga_XGBoost"]
)

harga_terakhir = float(
    prediksi_jan2027[
        "Harga_Terakhir_Aktual_Desember_2026"
    ]
)

# =========================================================
# 4. SIDEBAR DAN NAVIGASI
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div style="text-align:center; padding:12px 0 22px;">
            <div style="font-size:42px;">🌾</div>
            <h2 style="color:white; margin:0;">RicePredict</h2>
            <p style="color:#d5e5f5; font-size:12px;">
                XGBoost Forecasting System
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("### MENU NAVIGASI")

    halaman = st.radio(
        "Pilih halaman",
        [
            "Dashboard",
            "Prediksi",
            "Evaluasi Model",
            "Tentang Model",
        ],
        label_visibility="collapsed",
        key="menu_navigasi",
    )

    st.divider()

    st.markdown("### STATUS MODEL")
    st.success("Model XGBoost siap digunakan")

    st.write("**Algoritma**")
    st.write("Extreme Gradient Boosting")

    st.write("**Jumlah Pohon**")
    st.write("300")

    st.write("**Jumlah Fitur**")
    st.write("11")

    st.divider()

    st.markdown("### LOKASI DATA")
    st.write("Pontianak, Kalimantan Barat")

    st.divider()

    st.caption("RicePredict | Proyek Peramalan Bisnis")

# =========================================================
# 5. HEADER
# =========================================================

st.markdown(
    """
    <div class="main-header">
        <h1>🌾 RicePredict</h1>
        <p>
            Aplikasi Peramalan Harga Beras Kualitas Super I
            di Kota Pontianak menggunakan algoritma XGBoost.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# 6. HALAMAN DASHBOARD
# =========================================================

if halaman == "Dashboard":

    st.subheader("Dashboard")
    st.caption(
        "Ringkasan perkembangan harga beras dan performa "
        "model peramalan XGBoost."
    )

    # Ringkasan data

    st.markdown("### Ringkasan Dataset")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Data Historis",
        f"{len(data_historis):,} Bulan",
    )

    c2.metric(
        "Data Training",
        f"{pembagian['training']:,}",
    )

    c3.metric(
        "Data Testing",
        f"{pembagian['testing']:,}",
    )

    c4.metric(
        "Harga Terakhir",
        f"Rp{harga_terakhir:,.0f}",
    )

    st.divider()

    # Grafik harga historis

    st.markdown("### Perkembangan Harga Beras")

    st.caption(
        "Harga Beras Kualitas Super I di Kota Pontianak "
        "periode Januari 2021 sampai Desember 2026."
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=data_historis["Tanggal"],
            y=data_historis["Harga"],
            mode="lines+markers",
            name="Harga Historis",
            line=dict(
                width=3,
            ),
            marker=dict(
                size=6,
            ),
            hovertemplate=(
                "Tanggal: %{x|%B %Y}<br>"
                "Harga: Rp%{y:,.0f}/kg"
                "<extra></extra>"
            ),
        )
    )

    # Titik prediksi Januari 2027

    fig.add_trace(
        go.Scatter(
            x=[pd.Timestamp("2027-01-01")],
            y=[harga_prediksi_2027],
            mode="markers",
            name="Prediksi Januari 2027",
            marker=dict(
                size=15,
                symbol="star",
            ),
            hovertemplate=(
                "Prediksi Januari 2027<br>"
                "Harga: Rp%{y:,.3f}/kg"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        template="plotly_white",
        height=430,
        xaxis_title="Periode",
        yaxis_title="Harga Beras (Rp/kg)",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        margin=dict(
            l=20,
            r=20,
            t=35,
            b=20,
        ),
    )

    fig.update_yaxes(
        tickprefix="Rp",
        separatethousands=True,
    )

    st.plotly_chart(
        fig,
        width="stretch",
    )

    st.divider()

    # Informasi prediksi

    st.markdown("### Hasil Peramalan Januari 2027")

    p1, p2 = st.columns(2)

    p1.metric(
        "Prediksi Harga Januari 2027",
        f"Rp{harga_prediksi_2027:,.3f}/kg",
    )

    p2.metric(
        "Harga Aktual Desember 2026",
        f"Rp{harga_terakhir:,.0f}/kg",
    )

    st.caption(
        "Nilai prediksi diambil dari hasil pemodelan XGBoost "
        "yang tersimpan pada file hasil pengolahan."
    )

    st.divider()

    # Evaluasi model

    st.markdown("### Performa Model XGBoost")

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "MAE",
        f"Rp{metrik['mae']:,.2f}",
    )

    m2.metric(
        "RMSE",
        f"Rp{metrik['rmse']:,.2f}",
    )

    m3.metric(
        "MAPE",
        f"{metrik['mape']:.2f}%",
    )

# =========================================================
# 7. HALAMAN PREDIKSI
# =========================================================

elif halaman == "Prediksi":

    st.subheader("Prediksi Harga Beras")

    st.write(
        "Masukkan atau ubah data harga bulanan untuk memperoleh "
        "hasil peramalan pada bulan berikutnya."
    )

    if "data_input" not in st.session_state:
        st.session_state.data_input = pd.DataFrame(muat_contoh())

    data_edit = st.data_editor(
        st.session_state.data_input,
        num_rows="dynamic",
        width="stretch",
        key="editor_harga",
        column_config={
            "tanggal": st.column_config.TextColumn(
                "Bulan (YYYY-MM)",
            ),
            "harga": st.column_config.NumberColumn(
                "Harga (Rp/kg)",
                min_value=1,
                step=1,
                format="%d",
            ),
        },
    )

    col_prediksi, col_reset = st.columns(2)

    with col_prediksi:
        proses = st.button(
            "🔮 Proses Prediksi",
            type="primary",
            width="stretch",
        )

    with col_reset:
        reset = st.button(
            "↩️ Kembalikan Data Contoh",
            width="stretch",
        )

    if reset:
        st.session_state.data_input = pd.DataFrame(muat_contoh())
        st.rerun()

    if proses:

        baris = data_edit.to_dict(orient="records")

        try:
            hasil = prediksi_bulan_berikutnya(baris, model)

            st.success("Prediksi berhasil diproses!")

            st.markdown("### Hasil Peramalan")

            st.metric(
                label=f"Prediksi Harga {hasil['bulan_prediksi']}",
                value=hasil["prediksi_teks"],
            )

            a, b, c = st.columns(3)

            a.metric(
                "Harga Terakhir",
                f"Rp{hasil['harga_terakhir']:,.0f}/kg",
            )

            b.metric(
                "Perubahan Harga",
                f"Rp{hasil['selisih']:,.3f}/kg",
            )

            c.metric(
                "Perubahan Persentase",
                f"{hasil['selisih_persen']:.2f}%",
            )

            if hasil["peringatan"]:
                for pesan in hasil["peringatan"]:
                    st.warning(pesan)

            st.markdown("### Grafik Riwayat dan Prediksi")

            riwayat = pd.DataFrame(hasil["riwayat"])

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=riwayat["tanggal"],
                    y=riwayat["harga"],
                    mode="lines+markers",
                    name="Harga Historis",
                    line=dict(width=3),
                    marker=dict(size=7),
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=[hasil["tanggal_prediksi"]],
                    y=[hasil["prediksi"]],
                    mode="markers",
                    name="Hasil Prediksi",
                    marker=dict(size=14, symbol="star"),
                )
            )

            fig.update_layout(
                xaxis_title="Periode",
                yaxis_title="Harga (Rp/kg)",
                template="plotly_white",
                hovermode="x unified",
                margin=dict(l=20, r=20, t=35, b=20),
            )

            st.plotly_chart(fig, width="stretch")

        except ValidasiError as e:
            st.error("Data belum memenuhi ketentuan:")

            for pesan in e.galat:
                st.write(f"- {pesan}")

        except Exception as e:
            st.error(f"Terjadi kesalahan saat prediksi: {e}")

# =========================================================
# 8. HALAMAN EVALUASI MODEL
# =========================================================

elif halaman == "Evaluasi Model":

    st.subheader("Evaluasi Model XGBoost")

    st.write(
        "Evaluasi dilakukan menggunakan data testing untuk "
        "mengetahui tingkat kesalahan hasil peramalan."
    )

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Mean Absolute Error (MAE)",
        f"Rp{metrik['mae']:,.2f}",
    )

    m2.metric(
        "Root Mean Squared Error (RMSE)",
        f"Rp{metrik['rmse']:,.2f}",
    )

    m3.metric(
        "Mean Absolute Percentage Error (MAPE)",
        f"{metrik['mape']:.2f}%",
    )

    st.divider()

    st.markdown("### Penjelasan Metrik Evaluasi")

    st.markdown(
        """
        **1. Mean Absolute Error (MAE)**

        Mengukur rata-rata selisih absolut antara harga aktual
        dan harga hasil prediksi. Semakin kecil nilainya,
        semakin baik ketepatan prediksi.

        **2. Root Mean Squared Error (RMSE)**

        Mengukur akar dari rata-rata kuadrat kesalahan prediksi.
        Metrik ini memberikan penalti lebih besar terhadap
        kesalahan yang nilainya tinggi.

        **3. Mean Absolute Percentage Error (MAPE)**

        Mengukur rata-rata persentase kesalahan prediksi
        terhadap nilai aktual. Semakin kecil persentasenya,
        semakin baik hasil peramalan.
        """
    )

    st.divider()

    st.markdown("### Pembagian Data")

    d1, d2, d3 = st.columns(3)

    d1.metric("Data Awal", f"{pembagian['data_awal']:,}")
    d2.metric("Training", f"{pembagian['training']:,}")
    d3.metric("Testing", f"{pembagian['testing']:,}")

    st.info(
        "Data testing digunakan untuk mengukur performa model "
        "pada data yang tidak digunakan dalam proses pelatihan."
    )

# =========================================================
# 9. HALAMAN TENTANG MODEL
# =========================================================

elif halaman == "Tentang Model":

    st.subheader("Tentang Model XGBoost")

    st.write(
        """
        Extreme Gradient Boosting (XGBoost) merupakan algoritma
        machine learning berbasis ensemble yang membangun
        sejumlah pohon keputusan secara bertahap untuk
        menghasilkan prediksi.
        """
    )

    st.markdown("### Konfigurasi Model")

    konfigurasi = {
        "Parameter": [
            "Algoritma",
            "Objective",
            "Jumlah Pohon",
            "Learning Rate",
            "Max Depth",
            "Min Child Weight",
            "Subsample",
            "Colsample Bytree",
            "Reg Lambda",
            "Random State",
            "Tree Method",
        ],
        "Nilai": [
            "XGBoost Regressor",
            "reg:squarederror",
            "300",
            "0.05",
            "3",
            "2",
            "0.8",
            "0.8",
            "1",
            "42",
            "exact",
        ],
    }

    st.dataframe(
        pd.DataFrame(konfigurasi),
        hide_index=True,
        width="stretch",
    )

    st.divider()

    st.markdown("### Fitur yang Digunakan")

    fitur = [
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_6",
        "roll_mean_3",
        "roll_mean_6",
        "roll_std_3",
        "bulan",
        "kuartal",
        "bulan_sin",
        "bulan_cos",
    ]

    st.write(
        "Model menggunakan 11 fitur hasil feature engineering "
        "dari data historis harga beras."
    )

    kolom_fitur = st.columns(3)

    for i, nama_fitur in enumerate(fitur):
        with kolom_fitur[i % 3]:
            st.code(nama_fitur)

    st.divider()

    st.markdown("### Sumber Data")

    st.write(
        """
        Data yang digunakan merupakan data historis harga
        Beras Kualitas Super I di Kota Pontianak,
        Kalimantan Barat, yang bersumber dari PIHPS Nasional.
        """
    )

# =========================================================
# 10. PEMERIKSAAN KONSISTENSI MODEL
# =========================================================

st.divider()

with st.expander("🔍 Pemeriksaan Konsistensi Model"):

    st.write(
        "Bagian ini membandingkan hasil prediksi aplikasi "
        "dengan hasil referensi Google Colab."
    )

    try:
        cek = pemeriksaan_model(model)

        a, b, c = st.columns(3)

        a.metric(
            "Hasil Aplikasi",
            f"{cek['hasil_aplikasi']:,.3f}",
        )

        b.metric(
            "Referensi Colab",
            f"{cek['referensi_colab']:,.3f}",
        )

        c.metric(
            "Selisih",
            f"{cek['selisih']:,.6f}",
        )

        if cek["lolos"]:
            st.success(
                "Hasil aplikasi sesuai dengan referensi Google Colab."
            )
        else:
            st.error(
                "Hasil aplikasi belum sesuai dengan referensi Google Colab."
            )

    except Exception as e:
        st.error(f"Pemeriksaan gagal: {e}")

# =========================================================
# 11. FOOTER
# =========================================================

st.divider()

st.caption(
    "RicePredict | Peramalan Harga Beras Kualitas Super I "
    "di Kota Pontianak | Metode XGBoost"
)