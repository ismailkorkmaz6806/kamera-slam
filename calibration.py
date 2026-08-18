import cv2
import numpy as np
import socket
import struct
import select


# =====================================================
# SATRANÇ TAHTASI AYARLARI
# =====================================================

# Satranç tahtasının iç köşe sayısı
# 9 sütun ve 6 satır = 54 iç köşe
chessboard_size = (9, 6)


# =====================================================
# KALİBRASYON VERİLERİ
# =====================================================

# Satranç tahtasının gerçek dünyadaki 3D noktalarını
# saklayacağımız liste
objpoints = []

# Kameranın görüntüde bulduğu 2D köşe noktalarını
# saklayacağımız liste
imgpoints = []


# =====================================================
# 3D SATRANÇ TAHTASI NOKTALARINI OLUŞTUR
# =====================================================

# 54 tane 3D nokta oluşturuyoruz
# Her nokta [X, Y, Z] şeklinde tutulacak
objp = np.zeros(
    (6 * 9, 3),
    np.float32
)

# X ve Y koordinatlarını oluşturuyoruz
# Z koordinatı 0 olarak kalıyor
objp[:, :2] = np.mgrid[
    0:9,
    0:6
].T.reshape(
    -1,
    2
)


# =====================================================
# RASPBERRY PI BAĞLANTISI
# =====================================================

# Raspberry Pi'nin IP adresi
PI_IP = "192.168.137.50"

# Kamera server portu
PORT = 5000


# TCP socket oluştur
client_socket = socket.socket(
    socket.AF_INET,
    socket.SOCK_STREAM
)

# Raspberry Pi'ye bağlan
client_socket.connect(
    (PI_IP, PORT)
)

print("Raspberry Pi'ye bağlandı.")


# =====================================================
# GELEN VERİLER
# =====================================================

# Raspberry Pi'den gelen byte verilerini tutar
data = b""

# Görüntü uzunluk bilgisinin 4 byte olduğunu hesaplar
# !I = unsigned integer, network byte order
payload_size = struct.calcsize("!I")


# =====================================================
# KALİBRASYON AYARLARI
# =====================================================

# Kaç farklı görüntü kaydedeceğiz
target_images = 20

# Şu ana kadar kaç görüntü kaydedildi
image_count = 0


# =====================================================
# GÜNCEL FRAME ALMA FONKSİYONU
# =====================================================

def get_latest_frame():

    # Global data değişkenini kullanıyoruz
    global data

    # En son aldığımız frame
    latest_frame = None


    # -------------------------------------------------
    # FRAME AL
    # -------------------------------------------------

    while True:

        # Önce görüntü uzunluğu olan 4 byte'ı al
        while len(data) < payload_size:

            # Raspberry Pi'den veri al
            packet = client_socket.recv(4096)

            # Veri gelmezse bağlantı kopmuştur
            if not packet:
                return None

            # Gelen veriyi data'ya ekle
            data += packet


        # İlk 4 byte görüntünün uzunluğudur
        packed_msg_size = data[:payload_size]

        # Header'ı data'dan çıkar
        data = data[payload_size:]


        # 4 byte'ı gerçek sayıya çevir
        msg_size = struct.unpack(
            "!I",
            packed_msg_size
        )[0]


        # -------------------------------------------------
        # FRAME'İN TAMAMINI AL
        # -------------------------------------------------

        # JPEG görüntüsünün tamamı gelene kadar veri al
        while len(data) < msg_size:

            # Raspberry Pi'den veri al
            packet = client_socket.recv(4096)

            # Veri gelmezse bağlantı kopmuştur
            if not packet:
                return None

            # Gelen veriyi data'ya ekle
            data += packet


        # JPEG görüntüsünü data'dan ayır
        frame_data = data[:msg_size]

        # Kullanılan frame'i data'dan çıkar
        data = data[msg_size:]


        # -------------------------------------------------
        # JPEG → OPENCV
        # -------------------------------------------------

        # JPEG byte verisini NumPy dizisine çevir
        frame_array = np.frombuffer(
            frame_data,
            dtype=np.uint8
        )

        # JPEG'i OpenCV görüntüsüne çevir
        frame = cv2.imdecode(
            frame_array,
            cv2.IMREAD_COLOR
        )


        # Görüntü başarılı şekilde oluşturulduysa
        if frame is not None:

            # Güncel frame'i sakla
            latest_frame = frame


        # -------------------------------------------------
        # DAHA GÜNCEL FRAME VAR MI?
        # -------------------------------------------------

        # Socket'te bekleyen veri var mı kontrol et
        ready, _, _ = select.select(
            [client_socket],
            [],
            [],
            0
        )


        # Yeni veri yoksa elimizdeki son frame'i kullan
        if not ready:
            break


        # Yeni veri varsa döngü devam eder
        # Böylece eski frame'leri hızlıca tüketiriz


    return latest_frame


# =====================================================
# KAMERA DÖNGÜSÜ
# =====================================================

while True:

    # Mümkün olduğunca güncel görüntüyü al
    frame = get_latest_frame()


    # Görüntü alınamadıysa çık
    if frame is None:

        print(
            "Kameradan görüntü alınamadı."
        )

        break


    # =================================================
    # GRİ GÖRÜNTÜ
    # =================================================

    # Satranç tahtası tespitini gri görüntüde yapacağız
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )


    # =================================================
    # SATRANÇ TAHTASINI BUL
    # =================================================

    # Daha hızlı ve daha sağlam satranç tahtası
    # algılama yöntemi
    ret, corners = cv2.findChessboardCornersSB(
        gray,
        chessboard_size,
        None
    )


    # =================================================
    # SATRANÇ TAHTASI BULUNDU
    # =================================================

    if ret:

        # Köşe noktalarını daha hassas hale getir
        corners = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            (
                cv2.TERM_CRITERIA_EPS +
                cv2.TERM_CRITERIA_MAX_ITER,
                30,
                0.001
            )
        )


        # Bulunan köşeleri görüntü üzerine çiz
        cv2.drawChessboardCorners(
            frame,
            chessboard_size,
            corners,
            ret
        )


        # Kullanıcıya bilgi göster
        cv2.putText(
            frame,
            "Chessboard bulundu - SPACE = Kaydet",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )


    else:

        # Satranç tahtası bulunamadı
        cv2.putText(
            frame,
            "Chessboard araniyor...",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )


    # =================================================
    # KAYIT SAYISINI GÖSTER
    # =================================================

    cv2.putText(
        frame,
        f"Kayit: {image_count}/{target_images}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )


    # =================================================
    # GÖRÜNTÜYÜ GÖSTER
    # =================================================

    cv2.imshow(
        "Calibration Camera",
        frame
    )


    # Klavyeden tuş bekle
    key = cv2.waitKey(1) & 0xFF


    # =================================================
    # SPACE → KALİBRASYON GÖRÜNTÜSÜ KAYDET
    # =================================================

    if key == ord(" "):

        # Satranç tahtası bulunduysa kaydet
        if ret:

            # Gerçek dünya 3D noktalarını kaydet
            objpoints.append(
                objp.copy()
            )


            # Görüntüde bulunan 2D köşe noktalarını kaydet
            imgpoints.append(
                corners.copy()
            )


            # Kayıt sayısını artır
            image_count += 1


            print(
                f"Kalibrasyon görüntüsü kaydedildi: "
                f"{image_count}/{target_images}"
            )


        else:

            # Tahta bulunmadıysa kayıt yapma
            print(
                "Satranç tahtası bulunamadı, "
                "görüntü kaydedilmedi."
            )


    # =================================================
    # 20 GÖRÜNTÜ TAMAMLANDI
    # =================================================

    if image_count >= target_images:

        print(
            "20 kalibrasyon görüntüsü toplandı."
        )

        break


    # =================================================
    # Q → PROGRAMDAN ÇIK
    # =================================================

    if key == ord("q"):

        print(
            "Kalibrasyon durduruldu."
        )

        break


# =====================================================
# BAĞLANTILARI KAPAT
# =====================================================

# Raspberry Pi bağlantısını kapat
client_socket.close()

# OpenCV pencerelerini kapat
cv2.destroyAllWindows()


# =====================================================
# KALİBRASYON YAP
# =====================================================

if len(objpoints) >= 10 and 'gray' in dir():

    print()
    print("Kamera kalibrasyonu başlıyor...")


    # Son görüntünün boyutunu al
    image_size = gray.shape[::-1]


    # Kameranın iç parametrelerini hesapla
    #
    # camera_matrix:
    # Kameranın odak uzaklığı ve optik merkezini içerir.
    #
    # distortion_coefficients:
    # Lensin görüntüyü ne kadar büktüğünü gösterir.
    #
    # rotation_vectors:
    # Her kalibrasyon görüntüsündeki tahtanın dönüşünü verir.
    #
    # translation_vectors:
    # Her kalibrasyon görüntüsündeki tahtanın konumunu verir.

    ret, camera_matrix, distortion_coefficients, rotation_vectors, translation_vectors = cv2.calibrateCamera(
        objpoints,
        imgpoints,
        image_size,
        None,
        None
    )


    # =================================================
    # SONUÇLARI GÖSTER
    # =================================================

    print()
    print("========================================")
    print("KALİBRASYON TAMAMLANDI")
    print("========================================")


    # Kameranın iç matrisi
    print()
    print("Camera Matrix:")
    print(camera_matrix)


    # Lens bozulma katsayıları
    print()
    print("Distortion Coefficients:")
    print(distortion_coefficients)


    # Kalibrasyon hatası
    print()
    print("Kalibrasyon RMS hatası:")
    print(ret)


    # =================================================
    # KALİBRASYON SONUÇLARINI KAYDET
    # =================================================

    # Daha sonra SLAM kodunda kullanmak için
    # kamera bilgilerini dosyaya kaydediyoruz

    np.savez(
        "camera_calibration.npz",
        camera_matrix=camera_matrix,
        distortion_coefficients=distortion_coefficients
    )


    print()
    print(
        "Kalibrasyon bilgileri "
        "'camera_calibration.npz' dosyasına kaydedildi."
    )


else:

    # 10'dan az görüntü varsa
    # güvenilir kalibrasyon yapmıyoruz
    print()
    print(
        "Yeterli kalibrasyon görüntüsü yok."
    )

    print(
        f"Toplanan görüntü: {len(objpoints)}"
    )