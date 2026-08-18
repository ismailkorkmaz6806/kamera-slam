"""
network_client.py

Raspberry Pi'deki kamera server'ına bağlanmayı ve gelen JPEG
frame'leri ayrı bir thread'de sürekli okuyup en güncel kareyi
sunmayı sağlayan modül.

Diğer dosyalar (slam.py, object_detection.py vb.) bu modülü
import edip FrameReceiver sınıfını kullanır. Böylece bağlantı
mantığı tek bir yerde tutulur, her script kendi socket kodunu
tekrar yazmak zorunda kalmaz.
"""

import socket
import struct
import threading
import numpy as np
import cv2


class FrameReceiver:
    """
    Raspberry Pi'ye bağlanır, arka planda sürekli frame okur
    ve her zaman en güncel kareyi dışarıya sunar.

    Kullanım:
        receiver = FrameReceiver(pi_ip="192.168.137.50", port=5000)
        receiver.start()

        while True:
            frame = receiver.get_frame()
            if frame is None:
                continue
            ...

        receiver.stop()
    """

    def __init__(self, pi_ip, port):

        self.pi_ip = pi_ip
        self.port = port

        # "!I" -> 4 byte unsigned integer (frame uzunluk bilgisi)
        self.payload_size = struct.calcsize("!I")

        # TCP socket oluştur
        self.client_socket = socket.socket(
            socket.AF_INET,
            socket.SOCK_STREAM
        )

        # En son alınan (decode edilmiş) frame
        self._latest_frame = None

        # latest_frame'e güvenli erişim için kilit
        self._lock = threading.Lock()

        # Thread'in çalışıp çalışmayacağını kontrol eden bayrak
        self.running = False

        # Arka plan thread'i (start() çağrılınca oluşturulur)
        self._thread = None

    def connect(self):
        """Pi'deki server'a bağlanır."""

        self.client_socket.connect(
            (self.pi_ip, self.port)
        )

        print("Raspberry Pi'ye bağlandı.")

    def start(self):
        """
        Bağlantıyı kurar ve arka plan okuma thread'ini başlatır.
        """

        self.connect()

        self.running = True

        self._thread = threading.Thread(
            target=self._receive_loop,
            daemon=True
        )
        self._thread.start()

    def _receive_loop(self):
        """
        Arka planda sürekli çalışır. Socket'ten JPEG frame'leri
        okur, decode eder ve SADECE en son gelen kareyi saklar.
        Bu sayede işleme tarafı yavaş kalsa bile eski frame'ler
        otomatik atlanır, gecikme birikmez.
        """

        data = b""

        try:

            while self.running:

                # -----------------------------------------------
                # FRAME UZUNLUĞUNU AL
                # -----------------------------------------------

                while len(data) < self.payload_size:

                    packet = self.client_socket.recv(4096)

                    if not packet:
                        self.running = False
                        return

                    data += packet

                packed_msg_size = data[:self.payload_size]
                data = data[self.payload_size:]

                msg_size = struct.unpack(
                    "!I",
                    packed_msg_size
                )[0]

                # -----------------------------------------------
                # FRAME'İN TAMAMINI AL
                # -----------------------------------------------

                while len(data) < msg_size:

                    packet = self.client_socket.recv(4096)

                    if not packet:
                        self.running = False
                        return

                    data += packet

                frame_data = data[:msg_size]
                data = data[msg_size:]

                # -----------------------------------------------
                # JPEG → OPENCV GÖRÜNTÜSÜ
                # -----------------------------------------------

                frame = cv2.imdecode(
                    np.frombuffer(frame_data, dtype=np.uint8),
                    cv2.IMREAD_COLOR
                )

                if frame is None:
                    continue

                # Server (Picamera2) RGB888 formatında gönderiyor,
                # cv2.imencode BGR bekliyor ama RGB alıyor, bu yüzden
                # istemci tarafında renk kanallarını düzeltiyoruz.
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

                with self._lock:
                    self._latest_frame = frame

        except (ConnectionError, OSError):
            print("Bağlantı kesildi.")
            self.running = False

    def get_frame(self):
        """
        En son alınan kareyi döndürür (kopyasını).
        Henüz hiç frame gelmediyse None döner.
        """

        with self._lock:

            if self._latest_frame is None:
                return None

            return self._latest_frame.copy()

    def stop(self):
        """Thread'i durdurur ve bağlantıyı kapatır."""

        self.running = False

        # Önce socket'i kapat ki recv() blokluyorsa hemen
        # hata alıp döngüden çıksın
        try:
            self.client_socket.close()
        except OSError:
            pass

        if self._thread is not None:
            self._thread.join(timeout=2)