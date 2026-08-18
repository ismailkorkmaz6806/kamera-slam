"""
visualization.py

Görselleştirme ve Grafik Çizim Modülü
--------------------------------------
Bu modül SLAM boru hattı (Visual Odometry, YOLO Nesne Tespiti ve Derinlik)
tarafından üretilen verileri 2B ve 3B olarak görselleştirmekten sorumludur.

Temel Görevler:
1) ORB öznitelik noktalarını (keypoints) ve eşleşmeleri (matches) kamera akışında çizmek.
2) Triangulation ile elde edilen seyrek 3B nokta bulutunu uzayda modellemek.
3) Sayısal kararsızlık (1e16 fırlamaları) ve kamera arkasına düşen negatif Z noktalarını
   sert eksen sınırları (Clipping) ile eleyerek grafiği derli toplu bir oda ölçeğine oturtmak.
4) YOLO ile tespit edilip dünya koordinatına taşınan semantik nesneleri (board, insan vb.)
   doğrulama katsayılarına (seen_count) göre 3B uzayda ve 2B kuşbakışı haritada göstermek.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt


def draw_orb_keypoints(frame, keypoints):
    """
    Kamera karesinde tespit edilen ORB köşe/kenar noktalarını (Features) çizer.

    Parametreler:
        frame (np.ndarray): O anki renkli kamera görüntüsü (BGR).
        keypoints (list): cv2.ORB tarafından yakalanan öznitelik koordinatları.

    Döndürür:
        orb_frame (np.ndarray): Üzerine yeşil noktalar ve toplam özellik sayısı
                               yazılmış görüntü karesi.
    """
    # Keypoint noktalarını yeşil renkte orijinal karenin üstüne çiziyoruz
    orb_frame = cv2.drawKeypoints(
        frame, keypoints, None, color=(0, 255, 0)
    )

    # Kare üzerine kaç adet öznitelik yakalandığını yazıyoruz (SLAM sağlığı takibi)
    cv2.putText(
        orb_frame,
        f"Feature: {len(keypoints)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )
    return orb_frame


def draw_matches(prev_frame, prev_keypoints, frame, keypoints, good_matches):
    """
    İki ardışık kare arasında RANSAC ve Brute-Force Matcher ile başarılı
    eşleştirilen öznitelik noktalarını yan yana iki görüntü üzerinde çizgilerle birleştirir.

    Parametreler:
        prev_frame, prev_keypoints: Bir önceki karenin görüntüsü ve öznitelikleri.
        frame, keypoints: Mevcut karenin görüntüsü ve öznitelikleri.
        good_matches: Düşük Hamming mesafesine sahip en iyi eşleşmeler listesi.

    Döndürür:
        match_frame (np.ndarray): Yan yana getirilmiş iki kare ve eşleşme çizgileri.
    """
    return cv2.drawMatches(
        prev_frame, prev_keypoints,
        frame, keypoints,
        good_matches, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS  # Sadece başarılı eşleşenleri çiz
    )


def plot_3d_point_cloud(map_points, detected_objects=None, objects=None):
    """
    Dünya koordinat sistemine (World Coordinates) taşınmış olan tüm ortam noktalarını
    ve semantik nesneleri 3 Boyutlu Kartezyen Uzayda (X, Y, Z) çizer.

    Koordinat Sistemi Yönleri (OpenCV/SLAM Konvansiyonu):
        X: Sağa (+) / Sola (-) yatay eksen.
        Y: Aşağı (+) / Yukarı (-) dikey yükseklik ekseni.
        Z: Kameranın baktığı ileri derinlik yönü (+Z ileri, -Z kamera arkası).

    Filtreleme Mantığı:
        - 1e16 ölçek patlamasına karşı sert kutu sınırları (X: [-6, 6], Y: [-6, 6], Z: [-1, 14]) uygulanır.
        - Z < -1.0 olan kamera arkası hatalı triangulation verileri tamamen elenir.
        - Nesneler için 'seen_count >= 5' şartı ile tek karelik gürültü tespitler temizlenir.
    """
    # slam.py'den gelen değişken adı 'detected_objects' veya 'objects' olabilir, ikisini de karşıla
    obj_list = detected_objects if detected_objects is not None else objects

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # =========================================================================
    # 1. EKSEN VE ÇİZİM SINIRLARININ BELİRLENMESİ (CLIPPING LIMITS)
    # =========================================================================
    # Odanın fiziksel boyutlarına uygun sınırlar belirlenir.
    # Z_MIN = -1.0 seçilerek kameranın arkasına fırlayan negatif derinlikler engellenir.
    X_MIN, X_MAX = -6.0, 6.0
    Y_MIN, Y_MAX = -6.0, 6.0
    Z_MIN, Z_MAX = -1.0, 14.0

    # =========================================================================
    # 2. ORTAM NOKTALARINI FİLTRELEME VE ÇİZME (SPARSE POINT CLOUD)
    # =========================================================================
    valid_points = []
    if map_points is not None:
        for pt in map_points:
            x, y, z = pt
            # Yalnızca belirlenen oda kutusu sınırları içindeki geçerli noktaları listeye al
            if (
                X_MIN <= x <= X_MAX
                and Y_MIN <= y <= Y_MAX
                and Z_MIN <= z <= Z_MAX
            ):
                valid_points.append([x, y, z])

    # Geçerli nokta varsa yarı saydam gri noktalar halinde uzaya serp
    if len(valid_points) > 0:
        pts = np.array(valid_points)
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],
            c="gray",
            s=2,           # Küçük nokta boyutu
            alpha=0.5,     # Arka planı boğmaması için %50 şeffaflık
            label="Ortam noktaları",
        )

    # =========================================================================
    # 3. SEMANTİK NESNELERİ FİLTRELEME VE ÇİZME (OBJECT LOCALIZATION)
    # =========================================================================
    if obj_list:
        for obj in obj_list:
            # Gözlemlenme sayısını al (seen_count veya hit_count)
            seen_count = obj.get("seen_count", obj.get("hit_count", 5))

            # Filtre: En az 5 farklı karede doğrulanmamış geçici nesneleri çizme (gürültü engelleme)
            if seen_count >= 5:
                pos = obj.get("position", obj.get("center_3d", [0, 0, 0]))
                cls_name = obj.get("class_name", obj.get("class", "Object"))
                x, y, z = pos

                # Nesnenin koordinatları da grafik sınırları içinde mi kontrol et
                if (
                    X_MIN <= x <= X_MAX
                    and Y_MIN <= y <= Y_MAX
                    and Z_MIN <= z <= Z_MAX
                ):
                    # Özel eğitilmiş model (whiteboard vb.) kırmızı, genel COCO sınıfları mavi üçgenle gösterilir
                    color = "red" if obj.get("source") == "custom" else "blue"

                    # 3B uzayda nesne merkezini üçgen işaretçi ile göster
                    ax.scatter(
                        x,
                        y,
                        z,
                        c=color,
                        marker="^",
                        s=90,
                        edgecolors="black",
                    )

                    # Nesne ismini ve kaç kez görüldüğünü işaretçinin hemen üstüne yazdır
                    ax.text(
                        x,
                        y,
                        z + 0.3,  # İşaretçinin 30 cm üstüne yerleştirerek çakışmayı önle
                        f" {cls_name} ({seen_count})",
                        color=color,
                        fontsize=9,
                        weight="bold",
                        zorder=10,
                        bbox=dict(
                            boxstyle="round,pad=0.2",
                            facecolor="white",
                            edgecolor=color,
                            alpha=0.8,
                        ),
                    )

    # =========================================================================
    # 4. GRAFİK EKSEN VE GÖRÜNÜM AYARLARI
    # =========================================================================
    ax.set_title("Visual SLAM - 3D Point Cloud")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    # Eksenleri sabitleyerek Matplotlib'in 1e16'ya göre otomatik genişlemesini engelle
    ax.set_xlim([X_MIN, X_MAX])
    ax.set_ylim([Y_MIN, Y_MAX])
    ax.set_zlim([Z_MIN, Z_MAX])

    ax.legend()
    plt.show()


def plot_top_down_map(map_points, detected_objects=None, title="Kuşbakışı Harita (Top-Down)"):
    """
    3D Nokta Bulutunu ve Nesneleri X-Z Düzlemine İndirgeyerek 2D Kuşbakışı Harita Çizer.

    Neden Kuşbakışı Harita?
        - Robotik ve haritalamada 3D uzay bazen derinlik karmaşası yaratır.
        - Y ekseni (yükseklik/tavan-zemin) yok sayılarak X (sağ-sol) ve Z (ileri derinlik)
          üzerinden bir 2B mimari kat planı / oda krokisi elde edilir.
    """
    has_points = map_points is not None and len(map_points) > 0
    has_objects = detected_objects is not None and len(detected_objects) > 0

    if not has_points and not has_objects:
        print("Kuşbakışı harita oluşturulamadı (veri yok).")
        return

    fig, ax = plt.subplots(figsize=(8, 8))

    # =========================================================================
    # 1. 2D ORTAM NOKTALARINI ÇİZME
    # =========================================================================
    if has_points:
        points_array = np.array(map_points)
        # Sadece X ve Z ekseninde mantıklı oda aralığındaki noktaları al
        mask = (np.abs(points_array[:, 0]) < 10.0) & (np.abs(points_array[:, 2]) < 15.0)
        points_clean = points_array[mask]

        if len(points_clean) > 0:
            ax.scatter(
                points_clean[:, 0],  # X: Yatay eksen
                points_clean[:, 2],  # Z: Derinlik (Grafiğin dikey eksenine basılır)
                s=3,
                color="gray",
                alpha=0.4,
                label="Ortam noktaları"
            )

    # =========================================================================
    # 2. 2D KUŞBAKIŞI NESNELERİ ÇİZME
    # =========================================================================
    if has_objects:
        for obj in detected_objects:
            seen_count = obj.get("seen_count", obj.get("hit_count", 5))

            # Yeterince doğrulanmış nesneleri haritaya işle
            if seen_count >= 5:
                pos = obj.get("position", obj.get("center_3d", [0, 0, 0]))
                cls_name = obj.get("class_name", obj.get("class", "Object"))
                x = pos[0]
                z = pos[2]

                if abs(x) < 10.0 and abs(z) < 15.0:
                    color = "red" if obj.get("source") == "custom" else "blue"

                    # Kuşbakışı haritada nesne simgesi
                    ax.scatter(
                        x, z,
                        s=150,
                        marker="^",
                        color=color,
                        edgecolors="black",
                        zorder=5
                    )
                    # Nesne etiketi ve görülme sayısı
                    ax.annotate(
                        f"{cls_name} ({seen_count})",
                        (x, z),
                        textcoords="offset points",
                        xytext=(8, 8),
                        fontsize=9,
                        color=color,
                        weight="bold",
                    )

    # =========================================================================
    # 3. BAŞLANGIÇ / KAMERA REFERANS NOKTASI
    # =========================================================================
    # Kameranın ilk açıldığı koordinat sistemi başlangıcı (0, 0) yeşil yıldız ile işaretlenir
    ax.scatter(0, 0, s=120, marker="*", color="green", zorder=6, label="Başlangıç (Kamera)")

    ax.set_xlabel("X (Yatay - Metre)")
    ax.set_ylabel("Z (Derinlik / İleri - Metre)")
    ax.set_title(title)

    # 2B grafikte Z ekseni Y eksenine izdüşürüldüğü için sınırlar [-2, 15] yapılır
    ax.set_xlim([-6, 6])
    ax.set_ylim([-2, 15])
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.show()