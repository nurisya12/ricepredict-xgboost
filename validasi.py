"""Validasi input pengguna. Aturan utama: bulan harus berurutan, tanpa duplikat dan tanpa bulan terlewat."""
import math
import re
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from config import HARGA_MAKS, MAKS_BARIS, MIN_BARIS, RENTANG_LATIH

BULAN_ID = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus",
            "September", "Oktober", "November", "Desember"]


def nama_bulan(ts) -> str:
    return f"{BULAN_ID[ts.month - 1]} {ts.year}"


def rupiah(n) -> str:
    return "Rp" + f"{int(round(n)):,}".replace(",", ".")


def rupiah_desimal(n) -> str:
    """Format Indonesia dengan sampai 3 desimal tanpa nol di belakang, contoh 14283.625 -> Rp14.283,625"""
    teks = f"{float(n):,.3f}".rstrip("0").rstrip(".")
    bulat, _, desimal = teks.partition(".")
    return "Rp" + bulat.replace(",", ".") + ("," + desimal if desimal else "")


class ValidasiError(Exception):
    """Berisi SEMUA pesan kesalahan agar pengguna bisa memperbaiki sekaligus."""
    def __init__(self, galat):
        super().__init__("; ".join(galat))
        self.galat = list(galat)


@dataclass
class HasilValidasi:
    tanggal: list = field(default_factory=list)
    harga: list = field(default_factory=list)
    peringatan: list = field(default_factory=list)


def parse_harga(nilai) -> int:
    """Menerima 14250, '14250', '14.250', '14,250', 'Rp 14.250', 'Rp14.250/kg'. Hanya bilangan bulat rupiah."""
    if nilai is None or isinstance(nilai, bool):
        raise ValueError("harga kosong atau bukan angka")
    if isinstance(nilai, (int, float)):
        if isinstance(nilai, float) and (not math.isfinite(nilai) or not nilai.is_integer()):
            raise ValueError(f'format harga "{nilai}" tidak valid (gunakan bilangan bulat)')
        v = int(nilai)
    else:
        s = str(nilai).strip()
        if s == "":
            raise ValueError("harga kosong")
        s = re.sub(r"^rp\.?\s*", "", s, flags=re.I)
        s = re.sub(r"\s*/\s*kg$", "", s, flags=re.I).strip()
        if re.fullmatch(r"\d+", s):
            v = int(s)
        elif re.fullmatch(r"\d{1,3}([.,]\d{3})+", s):
            v = int(re.sub(r"[.,]", "", s))
        else:
            raise ValueError(f'format harga "{nilai}" tidak valid (contoh yang benar: 14250 atau 14.250)')
    if v <= 0:
        raise ValueError("harga harus lebih dari 0")
    if v > HARGA_MAKS:
        raise ValueError(f"harga {rupiah(v)} tidak wajar (kemungkinan salah ketik)")
    return v


def parse_tanggal(nilai) -> pd.Timestamp:
    """Menerima YYYY-MM, YYYY-MM-DD, MM/YYYY, atau DD/MM/YYYY. Hasil dinormalkan ke tanggal 1 pada bulan itu."""
    if nilai is None or str(nilai).strip() == "":
        raise ValueError("bulan kosong")
    s = str(nilai).strip()
    m = re.fullmatch(r"(\d{4})-(\d{1,2})(?:-(\d{1,2}))?", s)
    if m:
        th, bl, hr = int(m[1]), int(m[2]), int(m[3] or 1)
    else:
        m = re.fullmatch(r"(\d{1,2})/(\d{4})", s)
        if m:
            bl, th, hr = int(m[1]), int(m[2]), 1
        else:
            m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", s)
            if not m:
                raise ValueError(f'format bulan "{s}" tidak valid (gunakan YYYY-MM, contoh 2026-12)')
            hr, bl, th = int(m[1]), int(m[2]), int(m[3])
    try:
        date(th, bl, hr)
    except ValueError:
        raise ValueError(f'tanggal "{s}" tidak valid')
    if not 1900 <= th <= 2100:
        raise ValueError(f'tahun pada "{s}" di luar rentang yang diterima')
    return pd.Timestamp(th, bl, 1)


def validasi_input(baris) -> HasilValidasi:
    """baris: daftar dict {'tanggal': ..., 'harga': ...} sesuai urutan yang dimasukkan pengguna."""
    if not isinstance(baris, list):
        raise ValidasiError(["Data harus berupa daftar baris (bulan dan harga)."])
    galat = []
    if len(baris) < MIN_BARIS:
        galat.append(f"Data terlalu sedikit: dibutuhkan minimal {MIN_BARIS} bulan berurutan "
                     f"(diisi {len(baris)}), karena fitur lag_6 dan roll_mean_6 memerlukan 6 bulan sebelumnya.")
    if len(baris) > MAKS_BARIS:
        galat.append(f"Data terlalu banyak: maksimal {MAKS_BARIS} bulan.")
    if galat:
        raise ValidasiError(galat)

    tanggal, harga = [], []
    for i, b in enumerate(baris, 1):
        if not isinstance(b, dict):
            galat.append(f"Baris {i}: format tidak dikenali.")
            continue
        t = h = None
        try:
            t = parse_tanggal(b.get("tanggal"))
        except ValueError as e:
            galat.append(f"Baris {i}: {e}.")
        try:
            h = parse_harga(b.get("harga"))
        except ValueError as e:
            galat.append(f"Baris {i}: {e}.")
        tanggal.append(t)
        harga.append(h)
    if galat:                                   # perbaiki format dulu sebelum memeriksa urutan bulan
        raise ValidasiError(galat)

    # ---- Urutan bulan: harus berurutan, tanpa duplikat, tanpa bulan terlewat ----
    idx = [t.year * 12 + t.month for t in tanggal]
    for i in range(1, len(idx)):
        selisih = idx[i] - idx[i - 1]
        if selisih == 1:
            continue
        sebelum, sesudah = nama_bulan(tanggal[i - 1]), nama_bulan(tanggal[i])
        if selisih == 0:
            galat.append(f"Baris {i + 1}: bulan {sesudah} duplikat (sama dengan baris {i}).")
        elif selisih < 0:
            galat.append(f"Baris {i + 1}: bulan {sesudah} tidak berurutan (muncul setelah {sebelum}). "
                         "Urutkan dari bulan terlama ke terbaru.")
        else:
            hilang = [nama_bulan(tanggal[i - 1] + pd.DateOffset(months=k)) for k in range(1, selisih)]
            tampil = ", ".join(hilang[:3]) + (f", dan {len(hilang) - 3} bulan lain" if len(hilang) > 3 else "")
            galat.append(f"Baris {i + 1}: ada bulan yang terlewat antara {sebelum} dan {sesudah} ({tampil}).")
    if galat:
        raise ValidasiError(galat)

    # ---- Peringatan (tidak menolak data) -------------------------------------
    peringatan = []
    lo, hi = RENTANG_LATIH
    enam = harga[-6:]
    if min(enam) < lo or max(enam) > hi:
        peringatan.append(
            f"Harga pada 6 bulan terakhir ({rupiah(min(enam))} - {rupiah(max(enam))}) berada di luar rentang "
            f"data latih model ({rupiah(lo)} - {rupiah(hi)}). Model berbasis pohon keputusan tidak dapat "
            "mengekstrapolasi, sehingga hasil prediksi kurang andal.")
    elif min(harga) < lo or max(harga) > hi:
        peringatan.append("Sebagian data lama berada di luar rentang data latih model, tetapi tidak memengaruhi "
                          "fitur prediksi (hanya 6 bulan terakhir yang dipakai).")
    return HasilValidasi(tanggal=tanggal, harga=harga, peringatan=peringatan)
