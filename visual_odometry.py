"""
visual_odometry.py

Monoküler görsel odometri / SLAM çekirdek mantığı:
- ORB keypoint + descriptor çıkarımı
- İki frame arasında BFMatcher ile eşleştirme
- Essential Matrix + recoverPose ile kamera hareketini bulma
- Triangulation ile 3D nokta bulutu oluşturma
- Her 3D noktanın hangi 2B piksele karşılık geldiğini saklama

DRIFT AZALTMA:
Essential Matrix hesaplanırken RANSAC bir "inlier maskesi" döndürür
-- eşleşmelerin ne kadarının GÜVENİLİR (geometriye uygun) olduğunu
gösterir. Eğer inlier oranı düşükse (çoğu eşleşme RANSAC tarafından
"aykırı/gürültü" sayıldıysa), o karenin pose tahmini GÜVENİLMEZ
kabul edilip trajectory'ye YANSITILMAZ. Bu, tam bir "loop closure"
değildir ama kötü tahminlerin trajectory'yi bozup hata biriktirmesini
(drift) azaltır.

DAHA YOĞUN HARİTA:
- ORB nfeatures artırıldı (500 -> 1000)
- Triangulation her 3 karede bir değil, HER karede yapılıyor
  (triangulate_every_n_frames=1 varsayılan, istenirse artırılabilir)

Bu modül GÖRÜNTÜ ÇİZME (imshow, drawKeypoints vb.) işiyle
uğraşmaz -- sadece hesaplama yapar ve sonuçları döndürür.
Çizim işleri visualization.py'de.
"""

import cv2
import numpy as np


class VisualOdometry:

    def __init__(
        self,
        K,
        max_map_points=8000,
        triangulate_every_n_frames=2,
        min_inlier_ratio=0.3,
    ):
        """
        max_map_points:              haritada tutulacak maksimum
                                      nokta sayısı (daha yoğun harita
                                      için önceki 5000'den artırıldı)
        triangulate_every_n_frames:  triangulation kaç karede bir
                                      yapılsın (1 = her karede, daha
                                      yoğun ama daha yavaş; 3 = eski
                                      davranış)
        min_inlier_ratio:            RANSAC inlier oranı bu değerin
                                      ALTINDAYSA pose güncellemesi
                                      REDDEDİLİR (drift azaltma)
        """

        self.K = K

        # ORB dedektörü -- nokta sayısı 500'den 1000'e çıkarıldı,
        # daha fazla özellik noktası = daha yoğun triangulation
        # girdisi.
        self.orb = cv2.ORB_create(nfeatures=700)

        # Brute-force matcher (ORB binary descriptor -> Hamming)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        # Önceki frame / keypoint / descriptor
        self.prev_frame = None
        self.prev_keypoints = None
        self.prev_descriptors = None

        # Kamera pozisyonu (kümülatif rotation + translation)
        self.R_total = np.eye(3)
        self.t_total = np.zeros((3, 1))

        # Trajectory'yi çizeceğimiz siyah zemin
        self.trajectory_image = np.zeros((500, 500, 3), dtype=np.uint8)

        # 3D nokta bulutu
        self.map_points = []
        self.max_map_points = max_map_points

        # Son hesaplanan 2D->3D eşleşmeleri (nesne tespitiyle
        # eşleştirmek için kullanılır)
        self.last_points_3d = []

        self.triangulate_every_n_frames = triangulate_every_n_frames
        self.min_inlier_ratio = min_inlier_ratio

        # İstatistik: kaç pose tahmini kabul edildi, kaçı düşük
        # inlier oranı yüzünden reddedildi (drift azaltmanın ne
        # kadar devrede olduğunu görmek için faydalı)
        self.accepted_poses = 0
        self.rejected_poses = 0

        self.frame_count = 0

    def process_frame(self, frame):
        """
        Bir kareyi işler: keypoint çıkarır, önceki kareyle
        eşleştirir, hareketi hesaplar, trajectory ve map_points'i
        günceller.

        Döndürür (dict):
            keypoints, descriptors, good_matches, prev_frame,
            prev_keypoints, pose_found, points_3d
        """

        self.frame_count += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        keypoints, descriptors = self.orb.detectAndCompute(gray, None)

        good_matches = []
        pose_found = False

        prev_frame_for_result = self.prev_frame
        prev_keypoints_for_result = self.prev_keypoints

        if (
            self.prev_descriptors is not None
            and descriptors is not None
            and len(self.prev_descriptors) > 0
            and len(descriptors) > 0
        ):

            matches = self.bf.match(self.prev_descriptors, descriptors)
            matches = sorted(matches, key=lambda m: m.distance)
            good_matches = matches[:50]

            if len(good_matches) >= 8:

                pts1 = np.float32([
                    self.prev_keypoints[m.queryIdx].pt
                    for m in good_matches
                ])

                pts2 = np.float32([
                    keypoints[m.trainIdx].pt
                    for m in good_matches
                ])

                pose_found = self._estimate_pose(pts1, pts2)

        self.prev_frame = frame.copy()
        self.prev_keypoints = keypoints
        self.prev_descriptors = descriptors

        return {
            "keypoints": keypoints,
            "descriptors": descriptors,
            "good_matches": good_matches,
            "prev_frame": prev_frame_for_result,
            "prev_keypoints": prev_keypoints_for_result,
            "pose_found": pose_found,
            "points_3d": self.last_points_3d,
        }

    def _estimate_pose(self, pts1, pts2):
        """
        Essential Matrix + recoverPose ile kamera hareketini
        hesaplar. DRIFT AZALTMA: inlier oranı çok düşükse bu
        tahmin GÜVENİLMEZ kabul edilip trajectory'ye yansıtılmaz.

        Döndürür: pose kabul edilip uygulandıysa True, reddedildiyse
        ya da hesaplanamadıysa False.
        """

        E, mask = cv2.findEssentialMat(
            pts1, pts2, self.K,
            method=cv2.RANSAC, prob=0.999, threshold=1.0
        )

        if E is None or mask is None:
            self.rejected_poses += 1
            return False

        # mask -> her eşleşme için 1 (inlier) ya da 0 (aykırı/outlier).
        # inlier_ratio -> eşleşmelerin ne kadarının RANSAC tarafından
        # geometriye uygun (güvenilir) bulunduğu.
        inlier_ratio = float(np.sum(mask)) / len(mask)

        if inlier_ratio < self.min_inlier_ratio:
            # Bu karenin eşleşmeleri çok gürültülü/güvenilmez ->
            # pose'u KABUL ETME, trajectory'yi bu kötü tahminle
            # bozma. Bu, hatanın birikme (drift) hızını azaltır.
            self.rejected_poses += 1
            return False

        _, R, t, mask_pose = cv2.recoverPose(E, pts1, pts2, self.K)

        self.accepted_poses += 1

        # Kamera hareketini biriktir
        self.t_total = self.t_total + self.R_total @ t
        self.R_total = R @ self.R_total

        # Trajectory üzerinde konumu işaretle
        tx = int(self.t_total[0, 0] * 50 + 250)
        tz = int(self.t_total[2, 0] * 50 + 250)

        if 0 <= tx < 500 and 0 <= tz < 500:
            cv2.circle(self.trajectory_image, (tx, tz), 2, (0, 255, 0), -1)

        # Triangulation artık (varsayılan olarak) HER karede yapılır
        # -> daha yoğun bir nokta bulutu.
        if self.frame_count % self.triangulate_every_n_frames == 0:
            self.last_points_3d = self._triangulate(pts1, pts2, R, t)

        return True

    def _triangulate(self, pts1, pts2, R, t):
        """
        İki görüntüdeki eşleşen noktaları 3D'ye çevirir.

        Döndürür: bu karede triangulate edilen noktaların listesi,
        her biri {"pt2d": (u, v), "pt3d": [x, y, z]} formatında.
        """

        P1 = self.K @ np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = self.K @ np.hstack([R, t])

        points_4d = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
        points_3d = points_4d[:3] / points_4d[3]

        current_points = []

        for i in range(points_3d.shape[1]):

            x, y, z = points_3d[:, i]

            if np.isfinite(x) and np.isfinite(y) and np.isfinite(z) and abs(z) < 100:

                self.map_points.append([x, y, z])

                current_points.append({
                    "pt2d": pts2[i].tolist(),
                    "pt3d": [x, y, z],
                })

        if len(self.map_points) > self.max_map_points:
            self.map_points = self.map_points[-self.max_map_points:]

        return current_points