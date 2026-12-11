"""Konfigurasi dan konstanta aplikasi. Nilai-nilai di sini mengikuti proses di Google Colab."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ---- Berkas model dan data ------------------------------------------------
MODEL_JOBLIB = BASE_DIR / "model" / "Model_XGBoost_Pontianak.joblib"
MODEL_JSON = BASE_DIR / "model" / "Model_XGBoost_Pontianak.json"
DATA_CONTOH = BASE_DIR / "data" / "contoh_harga.csv"
DATA_EVALUASI = BASE_DIR / "data" / "evaluasi_model.json"

# ---- Model: harus sama dengan yang dilatih di Colab -----------------------
XGBOOST_VERSI_WAJIB = "3.4.1"
FITUR = ["lag_1", "lag_2", "lag_3", "lag_6", "roll_mean_3", "roll_mean_6", "roll_std_3",
         "bulan", "kuartal", "bulan_sin", "bulan_cos"]          # urutan SAMA dengan Colab
PARAMETER_MODEL = {                                            # hanya untuk PEMERIKSAAN (tidak dipakai melatih)
    "objective": "reg:squarederror", "n_estimators": 300, "learning_rate": 0.05, "max_depth": 3,
    "min_child_weight": 2, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0,
    "reg_alpha": 0.0, "gamma": 0.0, "random_state": 42, "tree_method": "exact",
}

# ---- Aturan input ---------------------------------------------------------
MIN_BARIS = 6          # lag_6 dan roll_mean_6 membutuhkan 6 bulan sebelumnya
MAKS_BARIS = 240
HARGA_MAKS = 1_000_000  # batas kewajaran untuk mendeteksi salah ketik (Rp/kg)
RENTANG_LATIH = (10000, 15000)   # rentang harga pada data latih (Jan 2021 - Des 2026)

# ---- Pemeriksaan otomatis saat model dimuat -------------------------------
REFERENSI_JAN2027 = 14283.625    # hasil model di Colab dari 72 data historis
TOLERANSI_PEMERIKSAAN = 0.01
