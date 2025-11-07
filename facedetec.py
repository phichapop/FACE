import sys
import cv2
import numpy as np
import dlib
import pickle
import os
import time
import requests
from PyQt6.QtWidgets import QApplication, QLabel, QWidget, QVBoxLayout, QHBoxLayout, QPushButton
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import QThread, pyqtSignal

# ----------- Config ESP32 ----------
ESP32_2_IP = "192.168.137.196"  # IP ของ ESP32 ตัวที่ 2

def send_esp32_command(cmd):
    try:
        url = f"http://{ESP32_2_IP}/{cmd}"
        requests.get(url, timeout=0.5)
    except:
        pass

# ----------- โหลดโมเดลใบหน้า -----------
face_detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
detector = dlib.get_frontal_face_detector()
sp = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')
model = dlib.face_recognition_model_v1('dlib_face_recognition_resnet_model_v1.dat')
FACE_DESC, FACE_NAME = pickle.load(open('trainset.pk', 'rb'))

# ----------- สร้างโฟลเดอร์ Unknown -----------
os.makedirs("unknown_faces", exist_ok=True)

# ----------- ฟังก์ชันตรวจสอบใบหน้า -----------
def recognize_face(face_img):
    img_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    dets = detector(img_rgb, 1)
    for d in dets:
        shape = sp(img_rgb, d)
        face_desc0 = np.array(model.compute_face_descriptor(img_rgb, shape, 1))
        distances = [np.linalg.norm(fd - face_desc0) for fd in FACE_DESC]
        idx = np.argmin(distances)
        if distances[idx] < 0.5:
            return FACE_NAME[idx], True
        else:
            return "Unknown", False
    return "NoFace", False

# ----------- Thread สำหรับกล้อง -----------
class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(object, str, object, object)

    def __init__(self, gui):
        super().__init__()
        self.last_unknown_save_time = 0
        self.last_seen_face_time = time.time()
        self.gui = gui  # ส่ง GUI instance เพื่อเช็ค manual override

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, 1.3, 5)
            status_text = "รอการตรวจจับ"
            unknown_face_img = None
            known_face_img = None

            current_time = time.time()

            # ตรวจ manual override 3 วิ
            manual_override = (current_time - self.gui.manual_override_time) < 3

            if len(faces) == 0:
                if not manual_override:
                    # รอ 5 วิ ก่อนปิดไม้
                    if current_time - self.last_seen_face_time > 5:
                        status_text = "ไม่พบใบหน้า → ปิดไม้กั้น"
                        send_esp32_command("close")
                    else:
                        status_text = "รอปิดไม้กั้น..."
            else:
                self.last_seen_face_time = current_time
                for (x, y, w, h) in faces:
                    x1 = max(0, x - 10)
                    y1 = max(0, y - 10)
                    x2 = min(frame.shape[1], x + w + 10)
                    y2 = min(frame.shape[0], y + h + 10)
                    face = frame[y1:y2, x1:x2]

                    name, known = recognize_face(face)
                    if known:
                        status_text = f"ยินดีต้อนรับ {name}! เปิดไม้กั้น"
                        color = (0, 255, 0)
                        known_face_img = face
                        if not manual_override:
                            send_esp32_command("open")
                    elif name == "Unknown":
                        status_text = "บุคคลแปลกหน้า! เปิดไม้กั้น"
                        color = (0, 0, 255)
                        unknown_face_img = face
                        if current_time - self.last_unknown_save_time > 5:
                            timestamp = time.strftime("%Y%m%d_%H%M%S")
                            cv2.imwrite(f"unknown_faces/unknown_{timestamp}.jpg", face)
                            self.last_unknown_save_time = current_time
                        if not manual_override:
                            send_esp32_command("open_unknown")
                    else:
                        color = (255, 255, 0)

                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(frame, name, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            self.change_pixmap_signal.emit(frame, status_text, known_face_img, unknown_face_img)

# ----------- GUI -----------
class BarrierGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ระบบเปิด-ปิดไม้กั้นด้วยใบหน้า")
        self.resize(1200, 600)

        self.image_label = QLabel()
        self.status_label = QLabel("สถานะ: รอการตรวจจับ")
        self.known_label = QLabel()
        self.known_label.setFixedSize(200, 200)
        self.known_label.setStyleSheet("border: 2px solid green;")
        self.unknown_label = QLabel()
        self.unknown_label.setFixedSize(200, 200)
        self.unknown_label.setStyleSheet("border: 2px solid red;")

        self.open_btn = QPushButton("เปิดไม้กั้น")
        self.close_btn = QPushButton("ปิดไม้กั้น")

        h_layout = QHBoxLayout()
        h_layout.addWidget(self.image_label)
        v_side = QVBoxLayout()
        v_side.addWidget(QLabel("บุคคลที่รู้จัก"))
        v_side.addWidget(self.known_label)
        v_side.addWidget(QLabel("บุคคลแปลกหน้า"))
        v_side.addWidget(self.unknown_label)
        v_side.addWidget(self.open_btn)
        v_side.addWidget(self.close_btn)
        h_layout.addLayout(v_side)

        main_layout = QVBoxLayout()
        main_layout.addLayout(h_layout)
        main_layout.addWidget(self.status_label)
        self.setLayout(main_layout)

        # Manual override
        self.manual_override_time = 0

        # Manual control
        self.open_btn.clicked.connect(self.open_barrier)
        self.close_btn.clicked.connect(self.close_barrier)

        # Start camera thread
        self.thread = VideoThread(self)
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.start()

    def open_barrier(self):
        send_esp32_command("open")
        self.status_label.setText("เปิดไม้กั้นด้วยมือ")
        self.manual_override_time = time.time()  # เริ่ม override

    def close_barrier(self):
        send_esp32_command("close")
        self.status_label.setText("ปิดไม้กั้นด้วยมือ")
        self.manual_override_time = time.time()  # เริ่ม override

    def update_image(self, cv_img, status_text, known_face_img, unknown_face_img):
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qt_image))

        # Known face
        if known_face_img is not None:
            kf_rgb = cv2.cvtColor(known_face_img, cv2.COLOR_BGR2RGB)
            kf_rgb = cv2.resize(kf_rgb, (200, 200))
            h2, w2, ch2 = kf_rgb.shape
            bytes_per_line2 = ch2 * w2
            qt_kf = QImage(kf_rgb.data, w2, h2, bytes_per_line2, QImage.Format.Format_RGB888)
            self.known_label.setPixmap(QPixmap.fromImage(qt_kf))
        else:
            self.known_label.clear()

        # Unknown face
        if unknown_face_img is not None:
            uf_rgb = cv2.cvtColor(unknown_face_img, cv2.COLOR_BGR2RGB)
            uf_rgb = cv2.resize(uf_rgb, (200, 200))
            h2, w2, ch2 = uf_rgb.shape
            bytes_per_line2 = ch2 * w2
            qt_uf = QImage(uf_rgb.data, w2, h2, bytes_per_line2, QImage.Format.Format_RGB888)
            self.unknown_label.setPixmap(QPixmap.fromImage(qt_uf))
        else:
            self.unknown_label.clear()

        # Update status
        self.status_label.setText(status_text)

    def closeEvent(self, event):
        self.thread.terminate()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = BarrierGUI()
    window.show()
    sys.exit(app.exec())
