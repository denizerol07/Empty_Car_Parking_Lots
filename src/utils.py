import cv2
import pickle
import numpy as np

class Park_classifier():
    """Geliştirilmiş park yeri sınıflandırıcı - daha iyi görüntü işleme ve adaptif threshold"""
    
    def __init__(self, car_park_positions_path, rect_width=None, rect_height=None):
        self.car_park_positions = self._read_positions(car_park_positions_path) 
        self.rect_height = 48 if rect_height is None else rect_height
        self.rect_width = 107 if rect_width is None else rect_width
    
    def _read_positions(self, car_park_positions_path):
        car_park_positions = None
        try:
            car_park_positions = pickle.load(open(car_park_positions_path, 'rb'))
        except Exception as e:
            print(f"Error: {e}\n Dosya okuma hatası.")
        return car_park_positions

    def classify(self, image, processed_image, threshold=900):
        """
        Geliştirilmiş sınıflandırma - hem piksel sayısı hem de yoğunluk kontrolü
        """
        empty_car_park = 0
        
        for idx, (x, y) in enumerate(self.car_park_positions):
            col_start, col_stop = x, x + self.rect_width
            row_start, row_stop = y, y + self.rect_height

            # Crop işlemi düzeltildi
            crop = processed_image[row_start:row_stop, col_start:col_stop]
            
            # Beyaz piksel sayısı
            count = cv2.countNonZero(crop)
            
            # Alan hesaplama
            area = crop.shape[0] * crop.shape[1]
            density = count / area if area > 0 else 0
            
            # Geliştirilmiş sınıflandırma - hem sayı hem yoğunluk
            # Boş park yerleri daha az beyaz piksel içerir
            is_empty = count < threshold and density < 0.25
            
            if is_empty:
                empty_car_park += 1
                color, thick = (0, 255, 0), 5  # Yeşil, kalın
            else:
                color, thick = (0, 0, 255), 2  # Kırmızı, ince
                
            # Çizim
            cv2.rectangle(image, (x, y), (x + self.rect_width, y + self.rect_height), 
                         color, thick)
                
        print("Boş park alanı sayısı: ", empty_car_park)
        print("Dolu park alanı sayısı: ", len(self.car_park_positions) - int(empty_car_park))
        print("Toplam park alanı sayısı: ", len(self.car_park_positions))
        
        return image

    def implement_process(self, image):
        """
        Geliştirilmiş görüntü işleme pipeline
        """
        # Gri tonlama
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Gaussian blur ile gürültü azaltma
        blur = cv2.GaussianBlur(gray, (5, 5), 1)
        
        # Adaptive threshold - daha hassas parametreler
        thresh = cv2.adaptiveThreshold(blur, 255, 
                                      cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY_INV, 
                                      blockSize=25, C=12)
        
        # Morfolojik işlemler
        kernel = np.ones((3, 3), np.uint8)
        
        # Önce erozyon sonra dilasyon (opening) - küçük gürültüleri temizler
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Dilasyon - nesneleri genişlet
        dilate = cv2.dilate(opening, kernel, iterations=2)
        
        return dilate

    def auto_calibrate_threshold(self, image):
        """
        Otomatik threshold kalibrasyonu - etiketli birkaç örnek kullanarak
        """
        processed = self.implement_process(image)
        counts = []
        
        for x, y in self.car_park_positions[:10]:  # İlk 10 örnek
            crop = processed[y:y+self.rect_height, x:x+self.rect_width]
            count = cv2.countNonZero(crop)
            counts.append(count)
            print(f"Pos ({x},{y}): {count} beyaz piksel")
        
        if counts:
            mean_count = np.mean(counts)
            suggested_threshold = mean_count * 0.8
            print(f"\nÖnerilen threshold: {suggested_threshold:.0f}")
            return int(suggested_threshold)
        return 900


# Demo fonksiyonu
def demo_with_calibration():
    """Kalibrasyon ve test içeren demo"""
    
    rect_width, rect_height = 107, 48
    car_park_positions_path = "data/source/CarParkPos2"
    image_path = "park2.jpg"
    
    classifier = Park_classifier(car_park_positions_path, rect_width, rect_height)
    image = cv2.imread(image_path)
    
    if image is None:
        print("Fotoğraf bulunamadı!")
        return
    
    # Otomatik kalibrasyon (opsiyonel)
    print("=== Otomatik Kalibrasyon ===")
    optimal_threshold = classifier.auto_calibrate_threshold(image.copy())
    
    # İşleme
    processed = classifier.implement_process(image)
    
    # Farklı threshold değerleriyle test
    thresholds = [700, 900, 1100, optimal_threshold]
    
    for thresh in thresholds:
        test_img = image.copy()
        result = classifier.classify(test_img, processed, threshold=thresh)
        
        cv2.imshow(f"Threshold: {thresh}", result)
        print(f"\nThreshold {thresh} için görüntü hazır - devam etmek için tuşa bas")
        
        k = cv2.waitKey(0)
        if k & 0xFF == ord('q'):
            break
        if k & 0xFF == ord('s'):
            cv2.imwrite(f"output_thresh_{thresh}.jpg", result)
            print(f"Kaydedildi: output_thresh_{thresh}.jpg")
    
    cv2.destroyAllWindows()


if __name__ == "__main__":
    demo_with_calibration()