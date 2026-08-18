"""
download_dataset.py

Roboflow Universe'den beyaz yazı tahtası (whiteboard) veri setini
indirir. YOLOv8 formatında kaydeder.

Kullanım:
    python download_dataset.py

NOT: İlk kullanımda Roboflow API anahtarı gerekir.
     1) https://app.roboflow.com adresine git
     2) Ücretsiz hesap oluştur
     3) Settings > API Key kısmından anahtarını kopyala
     4) Aşağıdaki API_KEY değişkenine yapıştır
"""

from roboflow import Roboflow


# =========================================================
# ROBOFLOW API ANAHTARI
# =========================================================
# Ücretsiz hesap oluşturup API anahtarını buraya yapıştır:

API_KEY = "sSYoDGV2qkqil86TH4mf"


# =========================================================
# VERİ SETİNİ İNDİR
# =========================================================

rf = Roboflow(api_key=API_KEY)


# ---------------------------------------------------------
# Whiteboard (Beyaz Yazı Tahtası) veri seti
# Roboflow Universe'den açık kaynak veri seti
# ---------------------------------------------------------

project = rf.workspace("biit").project("whiteboard-detection")
version = project.version(1)
dataset = version.download("yolov8", location="./dataset/whiteboard")

print()
print("Veri seti indirildi!")
print("Konum:", dataset.location)
print()
print("Sonraki adım: python train.py")
