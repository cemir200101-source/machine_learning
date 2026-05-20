import joblib
import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Excel Dosyalarını Yükle
excel_orijinal = r"C:\Users\PC\Desktop\dataset\marul_veri_seti.xlsx"
excel_sentetik = r"C:\Users\PC\Desktop\dataset\marul_artirilmis_veri_seti.xlsx"

df_orig = pd.read_excel(excel_orijinal)
df_orig = df_orig[(df_orig["Uygulama_Turu"].notna()) & (df_orig["Uygulama_Turu"] != "BILINMIYOR")]

df_syn = pd.read_excel(excel_sentetik)

# EĞİTİM SETİ = Sadece Sentetik Veriler
X_train = df_syn[["Bitki_Gercek_Alani_mm2", "Ortalama_Mavi", "Ortalama_Yesil", "Ortalama_Kirmizi", "Canlilik_Indeksi_ExG"]].values
y_train = df_syn["Uygulama_Turu"].values

# TEST SETİ = Sadece Orijinal Veriler
X_test = df_orig[["Bitki_Gercek_Alani_mm2", "Ortalama_Mavi", "Ortalama_Yesil", "Ortalama_Kirmizi", "Canlilik_Indeksi_ExG"]].values
y_test = df_orig["Uygulama_Turu"].values

print(f"Eğitim Seti Boyutu (SADECE SENTETİK): {X_train.shape[0]} satır.")
print(f"Test Seti Boyutu (SADECE ORİJİNAL): {X_test.shape[0]} satır.\n")

# Scaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Modeller
modeller = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Support Vector Machine (SVM)": SVC(probability=True, random_state=42),
    "k-Nearest Neighbors (k-NN)": KNeighborsClassifier(n_neighbors=5)
}

print("--- Modeller Tamamen Yabancı Orijinal Veri Seti ile Test Ediliyor ---")
for isim, model in modeller.items():
    if isim == "Random Forest":
        model.fit(X_train, y_train)
        tahminler = model.predict(X_test)
    else:
        model.fit(X_train_scaled, y_train)
        tahminler = model.predict(X_test_scaled)
        
    dogruluk = accuracy_score(y_test, tahminler)
    print(f" -> {isim} Gerçek Başarı Oranı: %{dogruluk*100:.2f}")

kayit_klasoru = r"C:\Users\PC\Desktop\dataset\MODELLER"
if not os.path.exists(kayit_klasoru):
    os.makedirs(kayit_klasoru)

# Modelleri tek tek kaydet
for isim, model in modeller.items():
    dosya_adi = f"{isim.replace(' ', '_').replace('(', '').replace(')', '')}.joblib"
    joblib.dump(model, os.path.join(kayit_klasoru, dosya_adi))

# Scaler nesnesini kaydet
joblib.dump(scaler, os.path.join(kayit_klasoru, "scaler.joblib"))

print("\nTÜM MODELLER VE SCALER BAŞARIYLA KAYDEDİLDİ!")
print(f"Klasör: {kayit_klasoru}")