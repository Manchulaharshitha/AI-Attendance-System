import cv2
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from datetime import datetime
from openpyxl import Workbook, load_workbook
import os
import sys
import time

print("🚀 App starting...")

# 🔥 FIX: Get EXE folder path (VERY IMPORTANT)
if getattr(sys, 'frozen', False):
    BASE_PATH = os.path.dirname(sys.executable)
else:
    BASE_PATH = os.path.dirname(os.path.abspath(__file__))

print("📂 BASE PATH:", BASE_PATH)

# 🔹 Load models (ALL FROM SAME FOLDER AS EXE)
yolo = YOLO(os.path.join(BASE_PATH, "yolov8n.pt"))

face_cascade = cv2.CascadeClassifier(
    os.path.join(BASE_PATH, "haarcascade_frontalface_default.xml")
)

if face_cascade.empty():
    print("❌ Haarcascade NOT loaded!")
    exit()

face_model = cv2.face.LBPHFaceRecognizer_create()
face_model.read(os.path.join(BASE_PATH, "face_model.xml"))

face_labels = np.load(
    os.path.join(BASE_PATH, "labels.npy"), allow_pickle=True
).item()

dog_model = load_model(os.path.join(BASE_PATH, "dog_model.h5"))

dog_labels = np.load(
    os.path.join(BASE_PATH, "dog_labels.npy"), allow_pickle=True
)

# 🔹 Attendance
attendance_excel = os.path.join(BASE_PATH, "attendance.xlsx")
logged_names = {}

if not os.path.exists(attendance_excel):
    wb = Workbook()
    ws = wb.active
    ws.append(["Name", "Time", "Date"])
    wb.save(attendance_excel)

def mark_attendance(name):
    now = datetime.now()
    time_str = now.strftime("%H:%M:%S")
    date_str = now.strftime("%Y-%m-%d")

    if name in logged_names:
        if (now - logged_names[name]).seconds < 30:
            return

    wb = load_workbook(attendance_excel)
    ws = wb.active
    ws.append([name, time_str, date_str])
    wb.save(attendance_excel)

    table.insert("", "end", values=(name, time_str))
    logged_names[name] = now

# GUI
window = tk.Tk()
window.title("AI Attendance System")

video_label = tk.Label(window)
video_label.pack()

table = ttk.Treeview(window, columns=("Name", "Time"), show="headings")
table.heading("Name", text="Name")
table.heading("Time", text="Time")
table.pack()

cap = None
running = False
frame_count = 0

def start_camera():
    global cap, running

    if not running:
        print("📷 Starting camera...")

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        time.sleep(2)

        if not cap.isOpened():
            cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
            time.sleep(2)

        if not cap.isOpened():
            print("❌ Camera not accessible")
            return

        running = True
        update_frame()

def stop_camera():
    global cap, running
    running = False
    if cap:
        cap.release()
    video_label.config(image="")

def update_frame():
    global frame_count

    if running and cap:
        ret, frame = cap.read()

        if not ret or frame is None:
            video_label.after(100, update_frame)
            return

        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
            label, conf = face_model.predict(face)
            name = face_labels[label] if conf < 100 else "Unknown"

            if name != "Unknown":
                mark_attendance(name)

            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(frame, name, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        if frame_count % 5 == 0:
            results = yolo(frame)

            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    label = yolo.names[cls]

                    if label == "dog":
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        crop = frame[y1:y2, x1:x2]

                        if crop.size == 0:
                            continue

                        img = cv2.resize(crop, (128,128)) / 255.0
                        img = np.expand_dims(img, axis=0)

                        pred = dog_model.predict(img, verbose=0)
                        cid = np.argmax(pred)
                        conf = np.max(pred)

                        if conf > 0.7:
                            dog_name = dog_labels[cid]
                            mark_attendance(dog_name)
                        else:
                            dog_name = "Unknown"

                        cv2.rectangle(frame, (x1,y1), (x2,y2), (255,0,0), 2)
                        cv2.putText(frame, dog_name,
                                    (x1, y1-10),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.7, (255,0,0), 2)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)

        video_label.imgtk = imgtk
        video_label.configure(image=imgtk)

    video_label.after(15, update_frame)

tk.Button(window, text="Start Camera", command=start_camera).pack()
tk.Button(window, text="Stop Camera", command=stop_camera).pack()

print("✅ App ready")
window.mainloop()