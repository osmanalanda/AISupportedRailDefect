import cv2
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ KAMERA AÇILAMADI! Başka bir uygulama (Zoom, Teams vb.) kullanıyor olabilir.")
else:
    print("✅ KAMERA BAŞARIYLA AÇILDI!")
    ret, frame = cap.read()
    if ret:
        print("✅ Görüntü verisi alınıyor.")
    else:
        print("❌ Kamera açık ama görüntü gelmiyor (Siyah Ekran).")
cap.release()