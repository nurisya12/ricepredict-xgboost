
"""
Memuat model XGBoost yang sudah dilatih dari file JSON.
Tidak melakukan pelatihan ulang dan tidak mengubah model.
"""

import threading

from config import (
    FITUR,
    MODEL_JSON,
    XGBOOST_VERSI_WAJIB,
)

_kunci = threading.Lock()
_model = None


class ModelError(RuntimeError):
    pass


def muat_model():
    global _model

    with _kunci:
        if _model is not None:
            return _model

        try:
            import xgboost
            from xgboost import XGBRegressor

            # Periksa versi XGBoost
            if xgboost.__version__ != XGBOOST_VERSI_WAJIB:
                raise ModelError(
                    f"Versi XGBoost tidak sesuai. "
                    f"Terpasang: {xgboost.__version__}, "
                    f"wajib: {XGBOOST_VERSI_WAJIB}"
                )

            # Periksa keberadaan file JSON
            if not MODEL_JSON.exists():
                raise ModelError(
                    f"File model JSON tidak ditemukan: {MODEL_JSON}"
                )

            # Muat model hasil pelatihan Colab
            model = XGBRegressor()
            model.load_model(str(MODEL_JSON))

            # Periksa jenis model
            if not isinstance(model, XGBRegressor):
                raise ModelError("File bukan model XGBRegressor.")

            booster = model.get_booster()

            # Periksa jumlah pohon
            jumlah_pohon = booster.num_boosted_rounds()

            if jumlah_pohon != 300:
                raise ModelError(
                    f"Jumlah pohon tidak sesuai. "
                    f"Ditemukan: {jumlah_pohon}, seharusnya: 300."
                )

            # Periksa nama dan urutan fitur
            nama_fitur = booster.feature_names

            if nama_fitur is None or list(nama_fitur) != FITUR:
                raise ModelError(
                    "Nama atau urutan 11 fitur model tidak sesuai."
                )

            _model = model

            print("MODEL XGBOOST BERHASIL DIMUAT")
            print("Sumber model: JSON")
            print("Jumlah pohon:", jumlah_pohon)
            print("Jumlah fitur:", len(nama_fitur))

            return _model

        except ModelError:
            raise

        except Exception as e:
            raise ModelError(
                f"Gagal memuat model XGBoost JSON: {e}"
            ) from e
