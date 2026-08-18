from picamera2 import Picamera2
import cv2
import socket
import struct
import time
import threading


# =====================================================
# KAMERA AYARLARI
# =====================================================

# Picamera2 nesnesini oluştur
picam2 = Picamera2()


# Çözünürlük 640x480 -> 1280x720'ye çıkarıldı. Sensör (IMX219)
# zaten çok daha yükseğini destekliyor, ama 1280x720 hem gerçek
# zamanlı SLAM hem de fotogrametri (COLMAP) için iyi bir denge --
# çok daha yükseğe çıkmak network/JPEG encode süresini uzatıp
# canlı akışta gecikmeye yol açabilir.
config = picam2.create_preview_configuration(
    main={
        "size": (1280, 720),
        "format": "RGB888"
    },
    buffer_count=1
)


# Oluşturduğumuz kamera ayarlarını uygula
picam2.configure(config)


# Kamerayı başlat
picam2.start()


# Kameranın başlaması için 2 saniye bekle
time.sleep(2)


# =====================================================
# JPEG KALİTESİ
# =====================================================

# 85 -> 95'e çıkarıldı. Fotogrametri (COLMAP) küçük detaylara
# (doku, kenar netliği) duyarlıdır, JPEG sıkıştırma artefaktları
# yeniden yapılandırma kalitesini düşürebilir. Canlı SLAM
# akışında bu biraz daha büyük veri demek ama artık çözünürlük
# zaten yükseldiği için ekstra bir kalite kaybını da önlemek
# mantıklı.
JPEG_QUALITY = 95


# =====================================================
# FPS AYARI
# =====================================================

FPS = 15

frame_time = 1 / FPS


# =====================================================
# PAYLAŞILAN VERİ (YAKALAMA THREAD'İ <-> GÖNDERME THREAD'İ)
# =====================================================

latest_capture = None

capture_lock = threading.Lock()

running = True


def capture_frames():
    """
    Arka planda sürekli çalışır. Kameradan mümkün olduğunca
    hızlı kare alır ve latest_capture'ı günceller.
    """

    global latest_capture, running

    while running:

        frame = picam2.capture_array()

        with capture_lock:
            latest_capture = frame


capture_thread = threading.Thread(
    target=capture_frames,
    daemon=True
)
capture_thread.start()


# =====================================================
# SERVER AYARLARI
# =====================================================

HOST = "0.0.0.0"
PORT = 5000


server_socket = socket.socket(
    socket.AF_INET,
    socket.SOCK_STREAM
)

server_socket.setsockopt(
    socket.SOL_SOCKET,
    socket.SO_REUSEADDR,
    1
)

server_socket.bind(
    (HOST, PORT)
)

server_socket.listen(1)


print("Laptop bağlantısı bekleniyor...")
print("Port:", PORT)


conn, addr = server_socket.accept()


print("Bağlanan cihaz:", addr)


conn.setsockopt(
    socket.IPPROTO_TCP,
    socket.TCP_NODELAY,
    1
)


# =====================================================
# GÖRÜNTÜ GÖNDERME (ANA DÖNGÜ)
# =====================================================

try:

    while running:

        start_time = time.time()

        with capture_lock:

            if latest_capture is None:
                continue

            frame = latest_capture.copy()

        success, encoded = cv2.imencode(
            ".jpg",
            frame,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                JPEG_QUALITY
            ]
        )

        if not success:
            continue

        data = encoded.tobytes()

        length = struct.pack(
            "!I",
            len(data)
        )

        conn.sendall(length + data)

        elapsed_time = time.time() - start_time
        sleep_time = frame_time - elapsed_time

        if sleep_time > 0:
            time.sleep(sleep_time)


except (KeyboardInterrupt, BrokenPipeError, ConnectionResetError):

    print("Bağlantı kesildi veya sunucu kapatılıyor...")


# =====================================================
# TEMİZ KAPATMA
# =====================================================

finally:

    running = False

    capture_thread.join(timeout=1)

    conn.close()

    server_socket.close()

    picam2.stop()

    print("Server kapatıldı.")