"""
train.py

YOLOv8n modelini beyaz yazı tahtası (whiteboard) tanıma için
eğitir. Mevcut COCO bilgisinin üzerine fine-tuning yapar.

Kullanım:
    python train.py

Eğitim tamamlandıktan sonra en iyi model şurada kaydedilir:
    runs/custom_detect/weights/best.pt

Bu modeli slam.py'de kullanmak için:
    python slam.py
"""

from ultralytics import YOLO
import torch


# =========================================================
# EĞİTİM AYARLARI
# =========================================================

# Önceden eğitilmiş YOLOv8n modelinden başla (transfer learning)
MODEL = "yolov8n.pt"

# Veri seti yapılandırma dosyası
DATA = "dataset/whiteboard/data.yaml"

# Eğitim döngüsü sayısı (50-100 arası iyi sonuç verir)
EPOCHS = 50

# Görüntü boyutu (640 standart)
IMGSZ = 640

# Batch boyutu (GPU belleğine göre ayarla, yetersizse 8'e düşür)
BATCH = 16


# =========================================================
# CİHAZ SEÇİMİ
# =========================================================

if torch.cuda.is_available():
    DEVICE = 0          # İlk GPU
    print(f"GPU bulundu: {torch.cuda.get_device_name(0)}")
else:
    DEVICE = "cpu"
    print("GPU bulunamadı, CPU ile eğitim yapılacak (yavaş olabilir).")


# =========================================================
# EĞİTİMİ BAŞLAT
# =========================================================

print()
print("=" * 50)
print("YOLOv8 ÖZEL EĞİTİM BAŞLIYOR")
print("=" * 50)
print(f"Model:    {MODEL}")
print(f"Veri:     {DATA}")
print(f"Epochs:   {EPOCHS}")
print(f"Cihaz:    {DEVICE}")
print("=" * 50)
print()

model = YOLO(MODEL)

results = model.train(
    data=DATA,
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=BATCH,
    device=DEVICE,
    project="runs",
    name="custom_detect",
    exist_ok=True,
    patience=10,          # 10 epoch iyileşme olmazsa erken dur
    save=True,
    plots=True,
)

print()
print("=" * 50)
print("EĞİTİM TAMAMLANDI!")
print("=" * 50)
print()
print("En iyi model: runs/custom_detect/weights/best.pt")
print("Son model:    runs/custom_detect/weights/last.pt")
print()
print("Şimdi slam.py'yi çalıştırabilirsin:")
print("  python slam.py")
