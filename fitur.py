"""
Feature engineering - SALINAN PERSIS proses di Google Colab.

Aturan (sama dengan Colab):
  lag_k        = harga bulan t-k (k = 1, 2, 3, 6)
  roll_mean_3  = rata-rata harga t-1..t-3     -> dibulatkan 6 desimal
  roll_mean_6  = rata-rata harga t-1..t-6     -> dibulatkan 6 desimal
  roll_std_3   = simpangan baku SAMPEL (ddof=1) harga t-1..t-3 -> dibulatkan 6 desimal
  bulan, kuartal = bulan (1-12) dan kuartal kalender (1-4) dari bulan yang diprediksi
  bulan_sin/cos  = sin/cos(2*pi*bulan/12) -> dibulatkan 10 desimal
Semua fitur harga memakai shift(1): harga bulan yang diprediksi TIDAK ikut dihitung.
"""
import numpy as np
import pandas as pd

from config import FITUR


def buat_fitur(d: pd.DataFrame) -> pd.DataFrame:
    """Fungsi yang sama dengan Colab. d memiliki kolom 'Tanggal' dan 'Harga'."""
    f = d.copy()
    y = f["Harga"]
    lalu = y.shift(1)                                    # hanya informasi sampai t-1 (anti-leakage)
    for k in (1, 2, 3, 6):
        f[f"lag_{k}"] = y.shift(k)
    f["roll_mean_3"] = lalu.rolling(3).mean().round(6)
    f["roll_mean_6"] = lalu.rolling(6).mean().round(6)
    f["roll_std_3"] = lalu.rolling(3).std().round(6)     # ddof=1 (bawaan pandas)
    f["bulan"] = f["Tanggal"].dt.month
    f["kuartal"] = f["Tanggal"].dt.quarter
    f["bulan_sin"] = np.sin(2 * np.pi * f["bulan"] / 12).round(10)
    f["bulan_cos"] = np.cos(2 * np.pi * f["bulan"] / 12).round(10)
    return f


def hitung_fitur_bulan_berikutnya(tanggal, harga):
    """
    tanggal: daftar pd.Timestamp (awal bulan, berurutan tanpa celah); harga: daftar harga.
    Mengembalikan (tanggal_bulan_berikutnya, DataFrame 1 baris berisi 11 fitur sesuai urutan Colab).
    Caranya sama dengan Colab saat memprediksi Januari 2027: menambah satu baris bulan berikutnya
    dengan harga kosong (NaN), menghitung fitur, lalu mengambil baris terakhir.
    """
    d = pd.DataFrame({"Tanggal": pd.to_datetime(list(tanggal)), "Harga": np.asarray(harga, dtype=float)})
    berikutnya = d["Tanggal"].iloc[-1] + pd.DateOffset(months=1)
    ext = pd.concat([d, pd.DataFrame({"Tanggal": [berikutnya], "Harga": [np.nan]})], ignore_index=True)
    fe = buat_fitur(ext)
    x = fe.iloc[[-1]][FITUR]
    if x.isna().any().any():
        raise ValueError("Fitur tidak lengkap: dibutuhkan minimal 6 bulan data berurutan.")
    return berikutnya, x.reset_index(drop=True)
