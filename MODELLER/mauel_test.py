import joblib
import numpy as np

# Kayıtlı Modelleri ve Scaler'ı Belleğe Yükle
klasor = r"C:\Users\PC\Desktop\dataset\MODELLER"

try:
    rf_model = joblib.load(f"{klasor}/Random_Forest.joblib")
    svm_model = joblib.load(f"{klasor}/Support_Vector_Machine_SVM.joblib")
    knn_model = joblib.load(f"{klasor}/k-Nearest_Neighbors_k-NN.joblib")
    scaler = joblib.load(f"{klasor}/scaler.joblib")
except FileNotFoundError:
    print(" HATA: Kayıtlı model dosyaları bulunamadı!")
    exit()

print("==================================================")
print("      MARUL UYGULAMA TAHMİN TESTİ     ")
print("==================================================\n")

MANUEL_ALAN     = 48711.59  # Bitki Gerçek Alanı (mm^2)
MANUEL_MAVI     = 62.29     # Ortalama Mavi Değeri
MANUEL_YESIL    = 199.46    # Ortalama Yeşil Değeri
MANUEL_KIRMIZI  = 177.46    # Ortalama Kırmızı Değeri
MANUEL_EXG      = 159.17    # Canlılık İndeksi (ExG)


# Veriyi modelin anlayacağı matris formatına getir
girdi_verisi = np.array([
    MANUEL_ALAN, 
    MANUEL_MAVI, 
    MANUEL_YESIL, 
    MANUEL_KIRMIZI, 
    MANUEL_EXG
]).reshape(1, -1)

# SVM ve k-NN için veriyi ölçeklendir
girdi_verisi_scaled = scaler.transform(girdi_verisi)

print(f"Girilen Öznitelik Değerleri:")
print(f" -> Alan: {MANUEL_ALAN} mm² | ExG Canlılık: {MANUEL_EXG}")
print(f" -> Renkler (R-G-B): {MANUEL_KIRMIZI} - {MANUEL_YESIL} - {MANUEL_MAVI}\n")
print("-" * 50)
print("MODELLERİN TAHMİN SONUÇLARI:")
print("-" * 50)

# ---  RANDOM FOREST TAHMİNİ ---
rf_tahmin = rf_model.predict(girdi_verisi)[0]
rf_olasiliklar = rf_model.predict_proba(girdi_verisi)[0]
rf_max_olasilik = np.max(rf_olasiliklar) * 100
print(f"🌲 [Random Forest]       --> TAHMİN: {rf_tahmin}  (Güven Skoru: %{rf_max_olasilik:.2f})")

# ---  k-NEAREST NEIGHBORS TAHMİNİ ---
knn_tahmin = knn_model.predict(girdi_verisi_scaled)[0]
knn_olasiliklar = knn_model.predict_proba(girdi_verisi_scaled)[0]
knn_max_olasilik = np.max(knn_olasiliklar) * 100
print(f"👥 [k-Nearest Neighbors] --> TAHMİN: {knn_tahmin}  (Güven Skoru: %{knn_max_olasilik:.2f})")

# ---  SUPPORT VECTOR MACHINE TAHMİNİ ---
svm_tahmin = svm_model.predict(girdi_verisi_scaled)[0]
svm_olasiliklar = svm_model.predict_proba(girdi_verisi_scaled)[0]
svm_max_olasilik = np.max(svm_olasiliklar) * 100
print(f"📈 [Support Vector Machine] -> TAHMİN: {svm_tahmin}  (Güven Skoru: %{svm_max_olasilik:.2f})")

print("\n" + "=" * 50)