"""Alur prediksi: validasi input -> hitung 11 fitur (sama dengan Colab) -> model.predict -> hasil."""
import csv
import json

from config import DATA_CONTOH, DATA_EVALUASI, FITUR, REFERENSI_JAN2027, TOLERANSI_PEMERIKSAAN
from fitur import hitung_fitur_bulan_berikutnya
from validasi import nama_bulan, rupiah_desimal, validasi_input


def muat_contoh():
    with open(DATA_CONTOH, newline="", encoding="utf-8") as f:
        return [{"tanggal": r["tanggal"], "harga": r["harga"]} for r in csv.DictReader(f)]


def muat_evaluasi():
    return json.loads(DATA_EVALUASI.read_text(encoding="utf-8"))


def prediksi_bulan_berikutnya(baris, model):
    v = validasi_input(baris)
    tgl_prediksi, x = hitung_fitur_bulan_berikutnya(v.tanggal, v.harga)
    hasil = round(float(model.predict(x)[0]), 3)
    terakhir = v.harga[-1]
    return {
        "sukses": True,
        "bulan_prediksi": nama_bulan(tgl_prediksi),
        "tanggal_prediksi": tgl_prediksi.strftime("%Y-%m"),
        "prediksi": hasil,
        "prediksi_teks": rupiah_desimal(hasil) + "/kg",
        "harga_terakhir": terakhir,
        "bulan_terakhir": nama_bulan(v.tanggal[-1]),
        "selisih": round(hasil - terakhir, 3),
        "selisih_persen": round((hasil - terakhir) / terakhir * 100, 3),
        "fitur": {k: (int(x[k].iloc[0]) if k in ("bulan", "kuartal") else float(x[k].iloc[0])) for k in FITUR},
        "riwayat": [{"tanggal": t.strftime("%Y-%m"), "label": nama_bulan(t), "harga": h}
                    for t, h in zip(v.tanggal, v.harga)],
        "peringatan": v.peringatan,
    }


def pemeriksaan_model(model):
    """Menjalankan 72 data contoh dan membandingkan dengan hasil Colab (Rp14.283,625)."""
    hasil = prediksi_bulan_berikutnya(muat_contoh(), model)["prediksi"]
    return {"hasil_aplikasi": hasil, "referensi_colab": REFERENSI_JAN2027,
            "selisih": round(hasil - REFERENSI_JAN2027, 6),
            "lolos": abs(hasil - REFERENSI_JAN2027) <= TOLERANSI_PEMERIKSAAN}
