"""
dense_reconstruction.py

Monoküler derinlik haritasından yoğun (dense) 3D nokta bulutu
oluşturma modülü:

  1) backproject_depth   — piksel + derinlik → 3D kamera koordinatı
  2) align_depth_scale   — sparse SLAM noktalarıyla ölçek hizalama
  3) DenseReconstructor  — nokta biriktirme, voxel downsample,
                           Open3D interaktif görselleştirme

Renklendirme: kameranın gerçek RGB renkleri kullanılır.

Kullanım:
    reconstructor = DenseReconstructor(voxel_size=0.05)

    # Her N karede bir:
    pts_cam, colors = backproject_depth(depth, frame, K, downsample=4)
    pts_world = R_cam_to_world @ pts_cam.T + t_cam_to_world
    reconstructor.add_points(pts_world.T, colors)

    # Program çıkışında:
    reconstructor.visualize(object_map)
"""

import numpy as np
import open3d as o3d


# =============================================================
# BACK-PROJECTION
# =============================================================

def backproject_depth(depth_map, frame_bgr, K, downsample=4,
                      max_depth=50.0):
    """
    Derinlik haritasını kamera koordinatında 3D noktalara çevirir.

    İşlem tamamen vektörize (NumPy meshgrid) — döngü yok.

    Parametreler
    ----------
    depth_map  : H×W float32, derinlik değerleri
    frame_bgr  : H×W×3 uint8,  BGR kamera karesi (renk kaynağı)
    K          : 3×3 kamera kalibrasyon matrisi
    downsample : alt örnekleme oranı (4 → her 4. piksel → 16× hız)
    max_depth  : bunun üzerindeki derinlikler atılır (aykırı değer)

    Döndürür
    -------
    points_cam : N×3 float64, kamera koordinatında noktalar
    colors_rgb : N×3 float64, [0,1] aralığında RGB renk
    """

    h, w = depth_map.shape

    # Alt örnekleme piksel indeksleri
    v_idx = np.arange(0, h, downsample)
    u_idx = np.arange(0, w, downsample)
    uu, vv = np.meshgrid(u_idx, v_idx)              # piksel grid

    depth_sampled = depth_map[vv, uu]                # H'×W' derinlik

    # Kamera iç parametreleri
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    # Back-projection formülü:
    #   X_c = (u - cx) · D / fx
    #   Y_c = (v - cy) · D / fy
    #   Z_c = D
    Z = depth_sampled
    X = (uu.astype(np.float64) - cx) * Z / fx
    Y = (vv.astype(np.float64) - cy) * Z / fy

    points = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)

    # Renk: BGR → RGB,  0–255 → 0–1
    colors_bgr = frame_bgr[vv, uu]                  # H'×W'×3
    colors_rgb = (
        colors_bgr[:, :, ::-1]
        .reshape(-1, 3)
        .astype(np.float64) / 255.0
    )

    # Geçersiz noktaları filtrele
    depths_flat = Z.flatten()
    valid = (
        (depths_flat > 0.01) &
        (depths_flat < max_depth) &
        np.all(np.isfinite(points), axis=1)
    )

    return points[valid], colors_rgb[valid]


# =============================================================
# SPARSE–DENSE ÖLÇEK HİZALAMA
# =============================================================

def align_depth_scale(depth_map, sparse_points_3d, K,
                      R_cam_to_world, t_cam_to_world,
                      min_matches=3):
    """
    Depth Anything göreceli derinlik üretir. Sparse SLAM
    noktalarının bilinen 3D konumlarını kullanarak derinlik
    haritasına ölçek faktörü hesaplar.

    Yöntem:
      1) Sparse dünya noktalarını kamera koordinatına geri dönüştür
      2) Kamera Z'sini depth_map'teki değerle karşılaştır
      3) Medyan oranı → ölçek faktörü

    Döndürür:
        scale : float — depth_map *= scale ile hizalanmış ölçek
    """

    if not sparse_points_3d or len(sparse_points_3d) < min_matches:
        return 1.0

    # Dünya → kamera dönüşümü
    R_w2c = R_cam_to_world.T
    t_w2c = -R_w2c @ t_cam_to_world

    h, w = depth_map.shape
    ratios = []

    for pt in sparse_points_3d:

        u_px = int(round(pt["pt2d"][0]))
        v_px = int(round(pt["pt2d"][1]))

        if not (0 <= u_px < w and 0 <= v_px < h):
            continue

        # Sparse noktanın kamera-yerel Z'si
        p_world = np.array(pt["pt3d"]).reshape(3, 1)
        p_cam = R_w2c @ p_world + t_w2c
        z_sparse = float(p_cam[2, 0])

        # Depth model'in aynı pikseldeki tahmini
        z_model = float(depth_map[v_px, u_px])

        if z_model > 0.01 and z_sparse > 0.01:
            ratios.append(z_sparse / z_model)

    if len(ratios) >= min_matches:
        return float(np.median(ratios))

    return 1.0


# =============================================================
# DENSE RECONSTRUCTOR
# =============================================================

class DenseReconstructor:
    """
    Yoğun nokta bulutunu biriktirir, voxel downsample ile
    belleği kontrol altında tutar ve Open3D ile interaktif
    olarak görselleştirir.
    """

    def __init__(self, voxel_size=0.05):
        """
        voxel_size : voxel grid boyutu (metre).
                     Küçük = ayrıntılı ama fazla bellek.
                     0.05 iyi bir başlangıç noktası.
        """
        self.global_pcd = o3d.geometry.PointCloud()
        self.voxel_size = voxel_size
        self.add_count = 0
        self.total_points_added = 0

    # ---------------------------------------------------------

    def add_points(self, points_world, colors_rgb):
        """
        Dünya koordinatındaki noktaları global buluta ekler.

        points_world : N×3 numpy array
        colors_rgb   : N×3 numpy array ([0,1])
        """

        if len(points_world) == 0:
            return

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_world)
        pcd.colors = o3d.utility.Vector3dVector(colors_rgb)

        self.global_pcd += pcd
        self.add_count += 1
        self.total_points_added += len(points_world)

        # Her 10 ekleme de bir voxel downsample → bellek kontrolü
        if self.add_count % 10 == 0:
            self.global_pcd = self.global_pcd.voxel_down_sample(
                self.voxel_size
            )
            n = len(self.global_pcd.points)
            print(
                f"[Dense] Voxel downsample: {n:,} nokta "
                f"(toplam eklenen: {self.total_points_added:,})"
            )

    # ---------------------------------------------------------

    def get_point_count(self):
        """Mevcut nokta sayısını döndürür."""
        return len(self.global_pcd.points)

    # ---------------------------------------------------------

    def visualize(self, object_map=None):
        """
        Biriken yoğun nokta bulutunu Open3D interaktif
        penceresinde gösterir.

        object_map : [{class_name, position, ...}, ...] listesi.
                     Varsa her nesne kırmızı küre ile işaretlenir.
        """

        # Son voxel downsample
        self.global_pcd = self.global_pcd.voxel_down_sample(
            self.voxel_size
        )

        n = len(self.global_pcd.points)

        if n == 0:
            print("[Dense] Görselleştirilecek nokta yok.")
            return

        geometries = [self.global_pcd]

        # Nesne işaretçileri (opsiyonel)
        if object_map:
            for obj in object_map:
                pos = obj["position"]

                # Kırmızı küre — nesne konumu
                sphere = o3d.geometry.TriangleMesh.create_sphere(
                    radius=0.15
                )
                sphere.translate(pos)
                sphere.paint_uniform_color([1.0, 0.0, 0.0])
                sphere.compute_vertex_normals()
                geometries.append(sphere)

        print(f"\n[Dense] {n:,} nokta görselleştiriliyor ...")
        print("[Dense] Mouse: döndür  |  Scroll: zoom  |  Q: kapat")

        o3d.visualization.draw_geometries(
            geometries,
            window_name="Dense 3D Reconstruction",
            width=1280,
            height=720,
            point_show_normal=False,
        )
