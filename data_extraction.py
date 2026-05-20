import cv2
import numpy as np
import pandas as pd
import os

# Klasör Yolu
BASE_DIR = r"C:\Users\PC\Desktop\dataset"

# --- KALİBRASYON AŞAMASI ---

KAGIT_ALANI = 4900.0
PIXEL_TO_MM2_RATIO = None

# Referans kağıdı
for root, dirs, files in os.walk(BASE_DIR):
    if "1000112969.jpg" in files:
        ref_img_path = os.path.join(root, "1000112969.jpg")
        ref_img = cv2.imread(ref_img_path)
        if ref_img is not None:
            # Kağıdın parlak yeşil çerçevesini yakalamak için HSV maskesi
            hsv_ref = cv2.cvtColor(ref_img, cv2.COLOR_BGR2HSV)
            alt_cerceve = np.array([35, 50, 50])
            ust_cerceve = np.array([75, 255, 255])
            cerceve_maske = cv2.inRange(hsv_ref, alt_cerceve, ust_cerceve)
            
            kagit_piksel_alani = np.sum(cerceve_maske == 255)
            if kagit_piksel_alani > 0:
                # 1 piksele düşen gerçek mm^2 alanı
                PIXEL_TO_MM2_RATIO = KAGIT_ALANI / kagit_piksel_alani
                print(f" Kalibrasyon Başarılı! 1 Piksel = {PIXEL_TO_MM2_RATIO:.6f} mm^2")
        break

# Eğer referans resim bulunamazsa 
if PIXEL_TO_MM2_RATIO is None:
    print(" Uyarı: Referans resim bulunamadı, standart piksel hesabı kullanılacak.")
    PIXEL_TO_MM2_RATIO = 1.0

# --- ANA VERİ TOPLAMA AŞAMASI ---
veri_havuzu = []

for klasor_adi in os.listdir(BASE_DIR):
    klasor_yolu = os.path.join(BASE_DIR, klasor_adi)
    
    if os.path.isdir(klasor_yolu):
        print(f"İşleniyor: {klasor_adi}")
        
        parcalar = klasor_adi.split('-')
        bitki_kod = parcalar[0]
        uygulama_turu = "-".join(parcalar[1:]) if len(parcalar) > 1 else "BILINMIYOR"
        
        for resim_adi in os.listdir(klasor_yolu):
            if resim_adi.lower().endswith(('.png', '.jpg', '.jpeg')):
                if resim_adi == "1000112969.jpg":
                    continue
                    
                resim_yolu = os.path.join(klasor_yolu, resim_adi)
                img = cv2.imread(resim_yolu)
                if img is None:
                    continue
                
                # Bitki Yaprak Alanını Maskeleme
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                alt_yesil = np.array([25, 35, 40])
                ust_yesil = np.array([85, 255, 255])
                yesil_maske = cv2.inRange(hsv, alt_yesil, ust_yesil)
                
                bitki_piksel_alani = np.sum(yesil_maske == 255)
                
                # Gerçek mm^2 cinsinden bitki alanı hesabı
                bitki_gercek_alani_mm2 = bitki_piksel_alani * PIXEL_TO_MM2_RATIO
                
                # Renk Öznitelikleri
                ortalama_mavi = np.mean(img[:, :, 0][yesil_maske == 255]) if bitki_piksel_alani > 0 else 0
                ortalama_yesil = np.mean(img[:, :, 1][yesil_maske == 255]) if bitki_piksel_alani > 0 else 0
                ortalama_kirmizi = np.mean(img[:, :, 2][yesil_maske == 255]) if bitki_piksel_alani > 0 else 0
                
                # Bitki Sağlık/Canlılık İndeksi (ExG)
                exg = (2 * ortalama_yesil) - ortalama_kirmizi - ortalama_mavi
                
                veri_havuzu.append({
                    "Klasor_Adi": klasor_adi,
                    "Bitki_Kodu": bitki_kod,
                    "Uygulama_Turu": uygulama_turu,
                    "Resim_Adi": resim_adi,
                    "Bitki_Gercek_Alani_mm2": round(float(bitki_gercek_alani_mm2), 2),
                    "Ortalama_Mavi": round(float(ortalama_mavi), 2),
                    "Ortalama_Yesil": round(float(ortalama_yesil), 2),
                    "Ortalama_Kirmizi": round(float(ortalama_kirmizi), 2),
                    "Canlilik_Indeksi_ExG": round(float(exg), 2)
                })

# Excel dosyasına aktar
df = pd.DataFrame(veri_havuzu)
excel_yolu = os.path.join(BASE_DIR, "marul_veri_seti.xlsx")
df.to_excel(excel_yolu, index=False)

print(f"\n Başarıyla tamamlandı! {len(df)} adet resim analiz edildi.")
print(f"Excel dosyanız oluşturuldu: {excel_yolu}")