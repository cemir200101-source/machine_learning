import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# 1. Kayıtlı Modelleri ve Verileri Yükle
klasor = r"C:\Users\PC\Desktop\dataset\MODELLER"
excel_orijinal = r"C:\Users\PC\Desktop\dataset\marul_veri_seti.xlsx"

# Modelleri çağır
rf_model = joblib.load(f"{klasor}/Random_Forest.joblib")
svm_model = joblib.load(f"{klasor}/Support_Vector_Machine_SVM.joblib")
knn_model = joblib.load(f"{klasor}/k-Nearest_Neighbors_k-NN.joblib")
scaler = joblib.load(f"{klasor}/scaler.joblib")

# Test edeceğimiz orijinal saf verileri oku (Modelin eğitimde hiç görmediği veriler)
df_orig = pd.read_excel(excel_orijinal)
df_orig = df_orig[(df_orig["Uygulama_Turu"].notna()) & (df_orig["Uygulama_Turu"] != "BILINMIYOR")]

X_test = df_orig[["Bitki_Gercek_Alani_mm2", "Ortalama_Mavi", "Ortalama_Yesil", "Ortalama_Kirmizi", "Canlilik_Indeksi_ExG"]].values
y_test = df_orig["Uygulama_Turu"].values

# Ölçeklendirilmiş test verisi (SVM ve KNN için)
X_test_scaled = scaler.transform(X_test)

# ==============================================================================
# GRAFİK 1: MODELLERİN BAŞARI ORANLARI KARŞILAŞTIRMASI (BAR PLOT)
# ==============================================================================
# Kodların daha önce verdiği gerçek başarı oranlarını buraya yazıyoruz
model_isimleri = ['Random Forest', 'k-NN', 'SVM']
basari_oranlari = [99.66, 67.83, 51.91]  # En son aldığımız gerçek test sonuçları

plt.figure(figsize=(8, 5))
sns.set_theme(style="whitegrid")
renkler = ['#2ecc71', '#3498db', '#e74c3c'] # Yeşil, Mavi, Kırmızı

barlar = sns.barplot(x=model_isimleri, y=basari_oranlari, palette=renkler)

# Barların üzerine yüzde değerlerini yazalım
for bar in barlar.patches:
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5, 
             f"%{bar.get_height():.2f}", 
             ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.title('Makine Öğrenmesi Modellerinin Saf Veri Seti Üzerindeki Başarı Oranları', fontsize=14, fontweight='bold', pad=15)
plt.ylabel('Doğruluk Oranı (Accuracy %)', fontsize=12)
plt.ylim(0, 110) # Grafiğin üstte payı kalsın

# Resmi kaydet
plt.savefig(r"C:\Users\PC\Desktop\dataset\modellerin_basari_oranlari.png", dpi=300, bbox_inches='tight')
plt.close()
print("📊 1. Grafik (Başarı Oranları) başarıyla kaydedildi.")

# ==============================================================================
# GRAFİK 2: RANDOM FOREST İÇİN CONFUSION MATRIX (KARMAŞIKLIK MATRİSİ)
# ==============================================================================
# En başarılı modelin tahminlerini alıyoruz
rf_tahminler = rf_model.predict(X_test)
sinif_isimleri = rf_model.classes_

cm = confusion_matrix(y_test, rf_tahminler, labels=sinif_isimleri)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
            xticklabels=sinif_isimleri, yticklabels=sinif_isimleri,
            cbar=False, annot_kws={"size": 12, "weight": "bold"})

plt.title('Random Forest Algoritması Karmaşıklık Matrisi (Confusion Matrix)', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Modelin Tahmin Ettiği Uygulama', fontsize=12, fontweight='bold')
plt.ylabel('Gerçekte Olan Uygulama (Doğru Sınıf)', fontsize=12, fontweight='bold')

# Resmi kaydet
plt.savefig(r"C:\Users\PC\Desktop\dataset\random_forest_confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.close()
print("🎯 2. Grafik (Confusion Matrix) başarıyla kaydedildi.")

print("\n🎉 Tüm grafikler hazır! Masaüstündeki klasöründen resimleri inceleyebilirsin.")