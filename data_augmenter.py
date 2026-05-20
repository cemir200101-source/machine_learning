import pandas as pd
import numpy as np
import os

orijinal_excel = r"C:\Users\PC\Desktop\dataset\marul_veri_seti.xlsx"
df = pd.read_excel(orijinal_excel)

# "BILINMIYOR" ve boş satırları temizle
df = df[df["Uygulama_Turu"].notna()]

# Öznitelikler (X) ve Etiket (y) olarak ayır
X_orijinal = df[["Bitki_Gercek_Alani_mm2", "Ortalama_Mavi", "Ortalama_Yesil", "Ortalama_Kirmizi", "Canlilik_Indeksi_ExG"]].values
y_orijinal = df["Uygulama_Turu"].values

print(f"Orijinal Temiz Veri Boyutu: {X_orijinal.shape[0]} satır.")

# Sentetik verileri biriktireceğimiz listeler
X_augmented = []
y_augmented = []

# 2 kat sentetik veri artırımı SMOTE (Synthetic Minority Over-sampling Technique) ile
for _ in range(2):
    std_devs = np.std(X_orijinal, axis=0)
    noise = np.random.normal(0, std_devs * 0.02, size=X_orijinal.shape) # %2 Gaussian Gürültüsü
    X_noisy = X_orijinal + noise
    
    X_augmented.append(X_noisy)
    y_augmented.append(y_orijinal)

# verileri birleştir
X_final_synthetic = np.vstack(X_augmented)
y_final_synthetic = np.concatenate(y_augmented)

# Artırılmış veriyi kaydet
df_augmented = pd.DataFrame(X_final_synthetic, columns=["Bitki_Gercek_Alani_mm2", "Ortalama_Mavi", "Ortalama_Yesil", "Ortalama_Kirmizi", "Canlilik_Indeksi_ExG"])
df_augmented["Uygulama_Turu"] = y_final_synthetic

#  Yeni Excel Dosyası Olarak Kaydet
kayit_yolu = os.path.join(os.path.dirname(orijinal_excel), "marul_artirilmis_veri_seti.xlsx")
df_augmented.to_excel(kayit_yolu, index=False)

print(f"Başarılı! Artırılmış veri seti kaydedildi ({df_augmented.shape[0]} satır).")
print(f"Yeni Dosya Yolu: {kayit_yolu}")