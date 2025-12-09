import cv2
import numpy as np
from src.utils import Park_classifier

def demostration():

    # rectangle width/height
    rect_width, rect_height = 27, 65

    # --- !!! BURASI ÖNEMLİ !!! ---
    # CarParkPos.pickle dosyayı kendin bu fotoğrafa göre işaretlemelisin.
    car_park_positions_path = "data/source/CarParkPos2"

    # Video yerine FOTOĞRAF kullanıyoruz
    image_path = "park2.jpg"      # ← senin yüklediğin fotoğraf

    # Classifier oluştur
    classifier = Park_classifier(car_park_positions_path, rect_width, rect_height)

    # Fotoğrafı yükle
    image = cv2.imread(image_path)

    if image is None:
        print("Fotoğraf bulunamadı!")
        return

    # İşle
    processed = classifier.implement_process(image)

    # Çiz
    result = classifier.classify(image, processed)

    # Göster
    cv2.imshow("Parking Classification", result)

    k = cv2.waitKey(0)
    if k & 0xFF == ord('s'):
        cv2.imwrite("output2.jpg", result)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    demostration()
