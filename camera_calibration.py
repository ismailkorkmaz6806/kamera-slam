"""
camera_calibration.py

calibration.py tarafından üretilen camera_calibration.npz
dosyasını yükler ve kamera matrisini (K) ile lens distorsiyon
katsayılarını (dist_coeffs) döndürür.

Dosya bulunamazsa, tahmini sabit değerlere geri döner (SLAM
yine çalışır ama sonuçlar daha az doğru olur) ve kullanıcıyı
terminalde uyarır.
"""

import numpy as np


def load_calibration(path="camera_calibration.npz"):
    """
    Kalibrasyon dosyasını yükler.

    Döndürür:
        K            -> 3x3 kamera matrisi (numpy array)
        dist_coeffs  -> lens distorsiyon katsayıları, ya da
                         dosya bulunamadıysa None
    """

    try:

        calibration_data = np.load(path)

        K = calibration_data["camera_matrix"]
        dist_coeffs = calibration_data["distortion_coefficients"]

        print("Kalibrasyon dosyası yüklendi:", path)
        print("Camera Matrix:")
        print(K)

        return K, dist_coeffs

    except FileNotFoundError:

        print(
            f"UYARI: '{path}' bulunamadı. "
            "Tahmini kamera matrisi kullanılacak, "
            "SLAM sonuçları daha az doğru olabilir."
        )

        focal = 500.0
        cx = 320.0
        cy = 240.0

        K = np.array([
            [focal, 0, cx],
            [0, focal, cy],
            [0, 0, 1]
        ], dtype=np.float64)

        return K, None