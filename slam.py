"""
slam.py

Ana program. Diğer modülleri (network_client, camera_calibration,
visual_odometry, visualization, object_detection) bir araya getirir:

  1) Pi'ye bağlanır, arka planda frame almaya başlar
  2) Kalibrasyon dosyasını yükler
  3) Her karede VisualOdometry ile hareket/harita hesaplar
  4) YOLO ile nesneleri tespit edip SLAM 3B noktalarıyla derinlik/mesafe çıkarır
  5) Tespit edilen nesneleri KALICI bir haritada biriktirir
  6) Sonuçları ekranda gösterir
  7) Çıkışta hem 3D nokta bulutunu hem de nesne haritasını çizer
"""

import time

import cv2
import numpy as np
import torch

from network_client import FrameReceiver
from camera_calibration import load_calibration
from visual_odometry import VisualOdometry
from visualization import draw_orb_keypoints, draw_matches, plot_3d_point_cloud, plot_top_down_map
from object_detection import ObjectDetector


# =========================================================
# AYARLAR
# =========================================================

PI_IP = "192.168.137.50"
PORT = 5000
CALIBRATION_FILE = "camera_calibration.npz"

# Özel eğitilmiş model (örn. whiteboard). Yoksa None bırak,
# sadece genel COCO modeli kullanılır.
CUSTOM_MODEL_PATH = "runs/detect/runs/custom_detect/weights/best.pt"

# Kare gelmediğinde CPU'yu boşuna meşgul etmemek için kısa bekleme.
EMPTY_FRAME_SLEEP = 0.01

# Bir nesnenin "aynı nesne" sayılması için iki tespit arasındaki
# maksimum mesafe. Önceki değer (0.5) çok sıkıydı -- monoküler
# SLAM'in ölçek/drift kaymaları yüzünden aynı fiziksel nesne
# zamanla 0.5 birimden fazla "kayabiliyor" ve yanlışlıkla YENİ bir
# nesne olarak ekleniyordu (örn. aynı whiteboard 4 ayrı kayıt oldu).
# 1.2'ye gevşetildi.
MERGE_DISTANCE = 2.5

# GÖRSEL BENZERLİK ile birleştirme için genişletilmiş mesafe sınırı.
# Normal MERGE_DISTANCE'ın çok üzerinde bir kayma olsa bile (drift
# yüzünden), eğer iki tespitin GÖRÜNÜMÜ (renk histogramı) çok
# benziyorsa, "muhtemelen aynı fiziksel nesne, sadece SLAM'in
# konum tahmini kaymış" kabul edip yine birleştiriyoruz. Bu sınırın
# ÜZERİNDEKİ mesafeler, görsel benzerlik ne olursa olsun asla
# birleştirilmez (aksi halde odanın iki ucundaki iki farklı ama
# görsel olarak benzer nesne yanlışlıkla birleşebilir).
MERGE_DISTANCE_WITH_VISUAL_MATCH = 6.0

# İki tespitin renk histogramları bu değerin ÜZERİNDE benzerse
# (cv2.compareHist, HISTCMP_CORREL -> 1.0 = birebir aynı,
# 0 = alakasız) görsel olarak "aynı nesne" kabul edilir.
HISTOGRAM_SIMILARITY_THRESHOLD = 0.7

# Bir nesnenin haritaya eklenmesi için o kutunun içinde en az
# kaç tane 3D nokta bulunması gerektiği
MIN_POINTS_FOR_POSITION = 3

# Final haritada GÖSTERİLECEK bir nesnenin en az kaç kez
# görülmüş olması gerektiği. Sadece 1-2 kez görülen kayıtlar
# genelde gürültü/hatalı eşleşmedir, haritayı temiz tutmak için
# gösterimde filtreleniyor (object_map'ten SİLİNMİYOR, sadece
# çizimde atlanıyor).
MIN_SEEN_COUNT_FOR_DISPLAY = 3

# Nesne tespiti (YOLO, hem COCO hem özel model) her karede
# çalıştırmak yerine her N karede bir çalıştırılır -- iki modelin
# birden her karede çalışması performansı ciddi düşürüp kamera
# akışını "takılmalı" hissettiriyordu. Aradaki karelerde en son
# tespit sonucu ekranda gösterilmeye devam eder (çizim için).
DETECT_EVERY_N_FRAMES = 2


# Farklı modeller (COCO İngilizce, özel model Türkçe) aynı fiziksel
# nesneye FARKLI isimler verebiliyor -- örn. COCO "person" derken
# özel model "insan" diyor. class_name birebir string eşitliğiyle
# karşılaştırıldığı için bunlar normalde asla birleşmiyordu. Bu
# sözlük, bilinen eşanlamlıları TEK bir "kanonik" isme çeviriyor.
CLASS_NAME_ALIASES = {
    "insan": "person",
    "people": "person",
    "human": "person",
}


def normalize_class_name(class_name):
    """
    Bilinen eşanlamlı sınıf isimlerini tek bir ortak isme çevirir.
    Sözlükte olmayan isimler OLDUĞU GİBİ döner (örn. "board",
    "chair" -- bunların COCO karşılığı yok, dokunmuyoruz).
    """

    return CLASS_NAME_ALIASES.get(class_name.lower(), class_name)


def compute_color_histogram(frame, box):
    """
    Bir tespit kutusunun içindeki bölgenin RENK HİSTOGRAMINI
    hesaplar -- bu, o bölgenin "görsel imzası" gibi düşünülebilir.
    İki farklı zamanda çekilen aynı fiziksel nesnenin histogramları
    birbirine çok benzer olur, farklı nesnelerinki farklı olur.

    HSV renk uzayı kullanılır (RGB'ye göre ışık değişimlerine
    karşı daha dayanıklıdır -- aynı whiteboard'a farklı ışıkta
    bakınca bile histogram çok değişmez).

    Döndürür: normalize edilmiş bir histogram (numpy array),
    kutunun geçersiz/boş olması durumunda None.
    """

    x1, y1, x2, y2 = box

    # Kutu koordinatlarını görüntü sınırları içinde tut (negatif
    # ya da görüntü dışına taşan değerler cv2'de hataya yol açar).
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame.shape[1], x2)
    y2 = min(frame.shape[0], y2)

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]

    hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    # Hue ve Saturation kanallarından 2D histogram -- Value (parlaklık)
    # kanalını kasıtlı olarak dışarıda bırakıyoruz, çünkü ışık
    # şiddeti değişse bile (gölge, farklı lamba vb.) Hue/Saturation
    # nesnenin RENGİNİ daha tutarlı temsil eder.
    hist = cv2.calcHist(
        [hsv_crop], [0, 1], None, [50, 60], [0, 180, 0, 256]
    )

    # Histogramı normalize et ki farklı boyuttaki kutular
    # (piksel sayısı farklı) adil şekilde karşılaştırılabilsin.
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)

    return hist


def update_object_map(object_map, class_name, position, confidence, source, histogram=None):
    """
    Yeni tespit edilen bir nesnenin konumunu, mevcut nesne
    haritasıyla (object_map listesi) karşılaştırır.

    Aynı fiziksel nesne (örn. whiteboard) SLAM her karede tekrar
    tekrar tespit ettiği için, her tespiti ayrı bir kayıt olarak
    eklersek harita binlerce tekrarlayan noktayla dolar. Bunun
    yerine: bu nesne zaten haritada var mı diye kontrol edip,
    varsa konumunu GÜNCELLERİZ, yoksa YENİ ekleriz.

    EŞLEŞTİRME MANTIĞI (iki aşamalı):
      1) Mesafe MERGE_DISTANCE'ın altındaysa -> direkt birleştir
         (normal, güvenli durum).
      2) Mesafe daha büyük ama MERGE_DISTANCE_WITH_VISUAL_MATCH'in
         altındaysa VE görsel (histogram) benzerliği yüksekse ->
         "muhtemelen SLAM drift'i yüzünden kaymış aynı nesne",
         yine birleştir.
      3) İkisi de sağlanmıyorsa -> farklı bir nesne, yeni kayıt.
    """

    position = np.array(position)

    for obj in object_map:

        # Farklı sınıftaki nesneleri asla birleştirmeyiz.
        if obj["class_name"] != class_name:
            continue

        distance = np.linalg.norm(np.array(obj["position"]) - position)

        # ---- Aşama 1: Yakın mesafe, direkt birleştir ----
        should_merge = distance < MERGE_DISTANCE

        # ---- Aşama 2: Uzak ama görsel olarak çok benziyor mu? ----
        if (
            not should_merge
            and distance < MERGE_DISTANCE_WITH_VISUAL_MATCH
            and histogram is not None
            and obj.get("histogram") is not None
        ):

            similarity = cv2.compareHist(
                obj["histogram"], histogram, cv2.HISTCMP_CORREL
            )

            if similarity > HISTOGRAM_SIMILARITY_THRESHOLD:
                should_merge = True

        if should_merge:

            # Aynı nesne kabul edildi -> konumu ortalayarak güncelle.
            obj["position"] = ((np.array(obj["position"]) + position) / 2).tolist()
            obj["confidence"] = max(obj["confidence"], confidence)
            obj["seen_count"] += 1

            # Histogramı da güncelle (en son görünüme göre) --
            # nesnenin ışık/açı değişse bile güncel kalmasını sağlar.
            if histogram is not None:
                obj["histogram"] = histogram

            # Eşleşme bulundu, fonksiyondan çık (yoksa aşağıdaki
            # "yeni ekle" satırına düşüp aynı nesne ikinci kez
            # eklenirdi).
            return

    # Hiçbir yakın eşleşme bulunamadı -> yeni nesne olarak ekle.
    object_map.append({
        "class_name": class_name,
        "position": position.tolist(),
        "confidence": confidence,
        "source": source,
        "seen_count": 1,
        "histogram": histogram,
    })


def match_detections_to_3d(detections, points_3d):
    """
    Her tespit (2D kutu) için, kutunun İÇİNE düşen 3D noktaları
    bulur ve bu noktaların MEDYANINI nesnenin konumu olarak kabul
    eder.

    Döndürür: [(detection, position_or_None), ...] şeklinde bir liste.
    position, yeterli 3D nokta bulunamadıysa None olur.

    DÜZELTME NOTU (önceki sürümdeki 2 hata giderildi):
      1) "u, v = ['pt2d']" -> "u, v = pt['pt2d']" yapıldı
         (sözlükten değer ÇEKMEK yerine sabit liste oluşturuluyordu).
      2) result.append(...) ve return result, artık if/else'in
         DIŞINDA, döngünün HER turunda çalışacak ve tüm tespitler
         işlendikten SONRA return edecek şekilde taşındı.
    """

    result = []

    for det in detections:

        x1, y1, x2, y2 = det["box"]

        points_in_box = []

        for pt in points_3d:

            # Düzeltildi: pt sözlüğünden "pt2d" değerini çekiyoruz.
            u, v = pt["pt2d"]

            if x1 <= u <= x2 and y1 <= v <= y2:
                points_in_box.append(pt["pt3d"])

        if len(points_in_box) >= MIN_POINTS_FOR_POSITION:
            position = np.median(points_in_box, axis=0)
        else:
            position = None

        # Düzeltildi: bu satır artık if/else'in DIŞINDA, yani
        # position bulunsa da bulunmasa da HER tespit için çalışır.
        result.append((det, position))

    # Düzeltildi: return artık for döngüsü TAMAMEN bittikten
    # sonra, en dışarıda -- tüm tespitler işlenmeden erken
    # çıkılmıyor.
    return result


def main():

    # ---------------------------------------------------
    # BAĞLANTI VE KALİBRASYON
    # ---------------------------------------------------

    receiver = FrameReceiver(PI_IP, PORT)
    receiver.start()

    try:
        K, dist_coeffs = load_calibration(CALIBRATION_FILE)
    except Exception as e:
        print(f"[HATA] Kalibrasyon dosyası yüklenemedi: {e}")
        receiver.stop()
        return

    vo = VisualOdometry(K)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        detector = ObjectDetector(
            model_path="yolov8n.pt",
            custom_model_path=CUSTOM_MODEL_PATH,
            device=device,
        )
    except Exception as e:
        print(f"[HATA] Nesne tespit modeli yüklenemedi: {e}")
        receiver.stop()
        return

    # Tespit edilen nesnelerin KALICI haritası. Program boyunca
    # birikir; her yeni tespit update_object_map ile ya mevcut bir
    # kayıtla birleştirilir ya da yeni eklenir.
    object_map = []

    # En son yapılan nesne tespitinin eşleşme sonucu -- YOLO'nun
    # ÇALIŞMADIĞI karelerde de ekranda göstermeye devam etmek için
    # saklanır (DETECT_EVERY_N_FRAMES nedeniyle her karede
    # çalıştırılmıyor, performans için).
    last_matched = []

    # Kaçıncı karedeyiz -- nesne tespit sıklığını kontrol etmek için.
    frame_index = 0

    # ---------------------------------------------------
    # ANA DÖNGÜ
    # ---------------------------------------------------

    try:
        while receiver.running:

            frame = receiver.get_frame()

            if frame is None:
                time.sleep(EMPTY_FRAME_SLEEP)
                continue

            try:
                if dist_coeffs is not None:
                    frame = cv2.undistort(frame, K, dist_coeffs)

                result = vo.process_frame(frame)

                frame_index += 1

                # ---- Nesne Tespiti ve 3B Mesafe Eşleştirme ----
                #
                # Performans için YOLO (hem COCO hem özel model) HER
                # karede değil, DETECT_EVERY_N_FRAMES'te bir kere
                # çalıştırılır. Aradaki karelerde bir önceki tespit
                # sonucu (last_matched) tekrar kullanılır -- ekranda
                # "kutu kaybolup gelmesin" diye.
                if frame_index % DETECT_EVERY_N_FRAMES == 0:

                    detections = detector.detect(frame)
                    points_3d = result.get("points_3d", [])
                    matched = match_detections_to_3d(detections, points_3d)
                    last_matched = matched

                else:
                    matched = last_matched

                for det, position in matched:

                    x1, y1, x2, y2 = map(int, det["box"])

                    if position is not None:

                        z = position[2]
                        dist = np.linalg.norm(position)

                        # Bu tespitin görsel imzasını (renk histogramı)
                        # hesapla -- drift nedeniyle konumu kaymış aynı
                        # nesneyi tanımak için kullanılacak.
                        histogram = compute_color_histogram(frame, (x1, y1, x2, y2))

                        # Bu nesneyi kalıcı haritaya ekle/güncelle.
                        # Sınıf ismi normalize ediliyor ki "insan"
                        # (özel model) ile "person" (COCO) aynı
                        # kişi olarak birleşebilsin.
                        update_object_map(
                            object_map,
                            normalize_class_name(det["class_name"]),
                            position,
                            det["confidence"],
                            det.get("source", "coco"),
                            histogram=histogram,
                        )

                        label = f"{det['class_name']} | Z: {z:.2f}m | D: {dist:.2f}m"
                        color = (0, 255, 0)

                    else:
                        label = f"{det['class_name']} ({det['confidence']:.2f})"
                        color = (255, 100, 0)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
                    )

                cv2.imshow("Object & 3D Detection", frame)

                # ---- Görselleştirme ----

                orb_frame = draw_orb_keypoints(frame, result["keypoints"])
                cv2.imshow("ORB - Raspberry Pi Camera", orb_frame)

                if result["good_matches"]:
                    match_frame = draw_matches(
                        result["prev_frame"],
                        result["prev_keypoints"],
                        frame,
                        result["keypoints"],
                        result["good_matches"],
                    )
                    cv2.imshow("BFMatcher", match_frame)

                cv2.imshow("Camera Trajectory", vo.trajectory_image)

            except Exception as e:
                print(f"[UYARI] Kare işlenirken hata oluştu: {e}")
                continue

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        pass

    finally:
        receiver.stop()
        cv2.destroyAllWindows()

        # Programdan çıkmadan önce haritadaki nesneleri özetle.
        print("\n--- Haritalanan Nesneler ---")
        for obj in object_map:
            print(
                f"{obj['class_name']}: konum={obj['position']}, "
                f"{obj['seen_count']} kez görüldü, "
                f"güven={obj['confidence']:.2f}"
            )

        # Pose kabul/red istatistiği -- kaç karenin drift-azaltma
        # kontrolü (min_inlier_ratio) yüzünden reddedildiğini gösterir.
        # Reddedilen oranı çok yüksekse (örn. %70+), min_inlier_ratio
        # değeri çok sıkı demektir, daha da düşürülebilir.
        total_poses = vo.accepted_poses + vo.rejected_poses
        if total_poses > 0:
            reject_pct = (vo.rejected_poses / total_poses) * 100
            print(
                f"\n--- Pose İstatistiği ---\n"
                f"Kabul edilen: {vo.accepted_poses}, "
                f"Reddedilen: {vo.rejected_poses} "
                f"(%{reject_pct:.0f} reddedildi)\n"
                f"Toplam harita noktası: {len(vo.map_points)}"
            )

    # ---------------------------------------------------
    # HARİTALARI GÖSTER (3D nokta bulutu + kuşbakışı)
    # ---------------------------------------------------
    #
    # Sadece 1-2 kez görülen kayıtlar genelde gürültü/hatalı
    # eşleşmedir -- gösterimden ÖNCE filtreleniyor (object_map'in
    # kendisi değişmiyor, sadece bu iki çizimde kullanılan kopya).
    reliable_objects = [
        obj for obj in object_map
        if obj["seen_count"] >= MIN_SEEN_COUNT_FOR_DISPLAY
    ]

    print(
        f"\n{len(object_map)} nesne kaydı bulundu, "
        f"{len(reliable_objects)} tanesi güvenilir kabul edildi "
        f"(seen_count >= {MIN_SEEN_COUNT_FOR_DISPLAY})."
    )

    plot_3d_point_cloud(vo.map_points, detected_objects=reliable_objects)
    plot_top_down_map(vo.map_points, detected_objects=reliable_objects)


if __name__ == "__main__":
    main()