import numpy as np
import pickle
import os

# CIFAR-10 için sınıf isimleri listesi
classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

def unpickle(file):
    """CIFAR-10 veri dosyalarını yüklemek için yardımcı fonksiyon."""
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict

# 1. VERİ SETİNİ YERELDEN YÜKLE
# Dosya yolları (odev1 klasörü içinde olduğu varsayılıyor)
data_batch_1_path = 'data_batch_1'
batch_meta_path = 'batches.meta'

print("--- CIFAR-10 k-NN Uygulaması ---")

# Dosyaların varlığını kontrol et
if not os.path.exists(data_batch_1_path):
    print(f"Hata: '{data_batch_1_path}' dosyası bulunamadı. Lütfen dataset dosyalarını aynı klasöre koyun.")
    exit()

# Veri setini yükle (Eğitim için data_batch_1 kullanılıyor)
batch1 = unpickle(data_batch_1_path)
X = batch1[b'data'] # Görüntü verileri
Y = np.array(batch1[b'labels']) # Etiketler

# 2. GÖRÜNTÜLERİ VEKTÖRE DÖNÜŞTÜR (FLATTEN)
# CIFAR-10 verisi zaten (10000, 3072) boyutunda düzleştirilmiş halde gelir.
# (32x32x3 = 3072)
X = X.astype("float32")

# 3. EĞİTİM VE TEST VERİSİNİ AYIR
# İlk 5000 örneği eğitim, sonraki 500 örneği test olarak ayıralım (hesaplama hızı için)
train_X = X[:5000]
train_y = Y[:5000]
test_X = X[5000:5500]
test_y = Y[5000:5500]

# 4. KULLANICIDAN GİRİŞ AL
print("\nMesafe Metriği Seçin:")
print("1 = L1 (Manhattan Distance)")
print("2 = L2 (Euclidean Distance)")
metric_choice = input("Seçiminiz (1/2): ")

try:
    k_input = input("k değerini giriniz (Örn: 3, 5): ").replace(',', '.')
    k = int(float(k_input))
except ValueError:
    print("Hata: Lütfen geçerli bir tam sayı giriniz.")
    exit()

# 5. k-NN HESAPLA
# Test verisinden rastgele bir örnek seçelim
random_index = np.random.randint(0, len(test_X))
sample_test_image = test_X[random_index]
true_label = test_y[random_index]

print(f"\nTest edilecek örnek ID: {random_index}")
print("Hesaplanıyor...")

distances = []

if metric_choice == '1':
    # L1 Mesafesi: sum(|x1 - x2|)
    distances = np.sum(np.abs(train_X - sample_test_image), axis=1)
    metric_name = "L1 (Manhattan)"
elif metric_choice == '2':
    # L2 Mesafesi: sqrt(sum((x1 - x2)^2))
    distances = np.sqrt(np.sum(np.square(train_X - sample_test_image), axis=1))
    metric_name = "L2 (Euclidean)"
else:
    print("Geçersiz seçim!")
    exit()

# En yakın k komşunun indekslerini bul
# distances dizisindeki en küçük k değerin indeksini alıyoruz
nearest_neighbor_indices = np.argsort(distances)[:k]

# Bu komşuların etiketlerini al
nearest_labels = train_y[nearest_neighbor_indices]

# En çok tekrar eden etiketi (majority vote) bul
predicted_label = np.bincount(nearest_labels).argmax()

# 6. SONUÇLARI YAZDIR
print("-" * 30)
print(f"Kullanılan Metrik: {metric_name}")
print(f"k Değeri: {k}")
print(f"Gerçek Sınıf: {classes[true_label]} ({true_label})")
print(f"Tahmin Edilen Sınıf: {classes[predicted_label]} ({predicted_label})")

if true_label == predicted_label:
    print("Sonuç: DOĞRU TAHMİN!")
else:
    print("Sonuç: YANLIŞ TAHMİN.")

print("-" * 30)
print("\nCIFAR-10 Sınıf Listesi:")
for i, name in enumerate(classes):
    print(f"{i}: {name}")
