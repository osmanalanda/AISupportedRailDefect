from flask import Flask, render_template, Response, jsonify
import cv2
from backend import HasarTespitSistemi
import threading
import time
import os
import datetime

app = Flask(__name__)

# Rapor Klasörü
REPORT_FOLDER = 'static/reports'
if not os.path.exists(REPORT_FOLDER):
    os.makedirs(REPORT_FOLDER)

report_log = []
last_save_time = 0 

# Modeller
print("--- TCDD YAPAY ZEKA SİSTEMİ BAŞLATILIYOR ---")
detector_v8 = HasarTespitSistemi('best.pt')
detector_v11 = HasarTespitSistemi('best2.pt')
detector_rt = HasarTespitSistemi('best_rt.pt') 
print("✅ Modeller Aktif!")

# Kamera
outputFrame = None 
lock = threading.Lock()
status_data = {
    "cam1": {"message": "Bekleniyor...", "danger": False},
    "cam2": {"message": "Bekleniyor...", "danger": False},
    "cam3": {"message": "Bekleniyor...", "danger": False}
}

def capture_frames():
    global outputFrame, lock
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened(): return

    while True:
        success, frame = cap.read()
        if success:
            with lock: outputFrame = frame.copy()
        else:
            cap.release()
            time.sleep(1)
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        time.sleep(0.01)

t = threading.Thread(target=capture_frames)
t.daemon = True
t.start()

def save_detection(frame, model_name, score, msg):
    global last_save_time, report_log
    current_time = time.time()
    if current_time - last_save_time > 3: # 3 saniye bekleme
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"detect_{timestamp}_{model_name}.jpg"
        filepath = os.path.join(REPORT_FOLDER, filename)
        cv2.imwrite(filepath, frame)
        
        log_entry = {
            "time": datetime.datetime.now().strftime("%H:%M:%S"),
            "date": datetime.datetime.now().strftime("%d.%m.%Y"),
            "model": model_name,
            "score": int(score * 100),
            "image": filename,
            "message": msg
        }
        report_log.insert(0, log_entry)
        last_save_time = current_time
        print(f"REPORT SAVED: {filename}")

def generate(model_id):
    global outputFrame, lock
    while True:
        with lock:
            if outputFrame is None: time.sleep(0.1); continue
            frame = outputFrame.copy()

        try:
            # Backend 4 değer döndürüyor
            if model_id == 1:
                frame, hasar, msj, score = detector_v8.goruntuyu_isle(frame)
                status_data["cam1"] = {"message": msj, "danger": hasar}
                model_name = "YOLOv8"
            elif model_id == 2:
                frame, hasar, msj, score = detector_v11.goruntuyu_isle(frame)
                status_data["cam2"] = {"message": msj, "danger": hasar}
                model_name = "YOLOv11" 
            elif model_id == 3:
                frame, hasar, msj, score = detector_rt.goruntuyu_isle(frame)
                status_data["cam3"] = {"message": msj, "danger": hasar}
                model_name = "RT-DETR"

            # Otomatik Raporlama (Sadece Skora Göre)
            if hasar and score > 0.50:
                save_detection(frame, model_name, score, msj)

        except Exception as e:
            print(f"Hata: {e}")

        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def index(): return render_template('index.html')

@app.route('/video_feed_1')
def video_feed_1(): return Response(generate(1), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video_feed_2')
def video_feed_2(): return Response(generate(2), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video_feed_3')
def video_feed_3(): return Response(generate(3), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_status')
def get_status(): return jsonify(status_data)

@app.route('/get_reports')
def get_reports(): return jsonify(report_log)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)