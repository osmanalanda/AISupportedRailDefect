import cv2
from ultralytics import YOLO, RTDETR

class HasarTespitSistemi:
    def __init__(self, model_yolu='best.pt'):
        print(f"Model yükleniyor: {model_yolu} ...")
        try:
            if "rt" in model_yolu.lower():
                self.model = RTDETR(model_yolu)
            else:
                self.model = YOLO(model_yolu)
            
            self.class_names = self.model.names
            print(f"✅ {model_yolu} Hazır!")
        except Exception as e:
            print(f"❌ MODEL HATA: {e}")

    def goruntuyu_isle(self, frame):
        hasar_var_mi = False
        mesaj = "RAYLAR TEMIZ"
        guven_orani = 0.0 # Varsayılan

        # Güven eşiği 0.50
        results = self.model(frame, conf=0.45, verbose=False)
        islenmis_kare = results[0].plot()

        if len(results[0].boxes) > 0:
            hasar_var_mi = True
            
            # En yüksek skoru al
            ilk_hasar_id = int(results[0].boxes.cls[0])
            guven_orani = float(results[0].boxes.conf[0])
            hasar_ismi = self.class_names[ilk_hasar_id]
            
            mesaj = f"DİKKAT: {hasar_ismi} (%{int(guven_orani*100)})"

        # Sadece 4 değer döndürüyoruz (Pas analizi yok)
        return islenmis_kare, hasar_var_mi, mesaj, guven_orani