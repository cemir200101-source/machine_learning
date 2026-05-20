import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Orijinal Veriyi Yükle
excel_orijinal = r"C:\Users\PC\Desktop\dataset\marul_veri_seti.xlsx"
df = pd.read_excel(excel_orijinal)

# BILINMIYOR'ları temizle
df = df[(df["Uygulama_Turu"].notna()) & (df["Uygulama_Turu"] != "BILINMIYOR")]

# 2. Grafik Alanını Ayarla
plt.figure(figsize=(11, 7))
sns.set_theme(style="whitegrid")

# Doğrudan Excel sütunlarını eşleştiriyoruz: X=Alan, Y=ExG, Renk=Uygulama Türü
sns.scatterplot(
    data=df, 
    x="Bitki_Gercek_Alani_mm2", 
    y="Canlilik_Indeksi_ExG", 
    hue="Uygulama_Turu", 
    palette="tab10", 
    s=70, 
    alpha=0.8,
    edgecolor='k'
)

# Grafik Başlıkları ve Eksen İsimleri (Tam senin istediğin gibi net)
plt.title('Marul Bitkilerinin Alan ve Canlılık İndeksine (ExG) Göre Gerçek Dağılımı', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Bitki Gerçek Alanı (mm²)', fontsize=12, fontweight='bold')
plt.ylabel('Canlılık İndeksi (ExG Değeri)', fontsize=12, fontweight='bold')

# Lejantı (Renk kutusunu) yan tarafa şıkça yerleştir
plt.legend(title="Uygulama Türleri", bbox_to_anchor=(1.05, 1), loc='upper left', frameon=True)

# Resmi Kaydet
plt.savefig(r"C:\Users\PC\Desktop\dataset\marul_gercek_dagilim.png", dpi=300, bbox_inches='tight')
plt.close()

print("🎯 Yeni, anlaşılır ve sade dağılım grafiğin kaydedildi: marul_gercek_dagilim.png")