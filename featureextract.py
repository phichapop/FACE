import numpy as np
import cv2
import dlib
import os
import pickle

path = r"C:\face\facedata"
detector = dlib.get_frontal_face_detector()
sp = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')
model = dlib.face_recognition_model_v1('dlib_face_recognition_resnet_model_v1.dat')

FACE_DESC = []
FACE_NAME = []

for fn in os.listdir(path):
    if fn.lower().endswith('.jpg'):
        img_path = os.path.join(path, fn)
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print("ไม่สามารถอ่านไฟล์:", img_path)
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        dets = detector(img_rgb, 1)
        for k, d in enumerate(dets):
            shape = sp(img_rgb, d)
            face_desc = model.compute_face_descriptor(img_rgb, shape, 1)
            FACE_DESC.append(face_desc)
            print('loading...', fn)

            name = os.path.splitext(fn)[0]  # ชื่อไฟล์ไม่รวม .jpg
            if '_' in name:
                name = name[:name.index('_')]
            FACE_NAME.append(name)

pickle.dump((FACE_DESC, FACE_NAME), open('trainset.pk', 'wb'))
print("บันทึก trainset.pk เรียบร้อยแล้ว")
