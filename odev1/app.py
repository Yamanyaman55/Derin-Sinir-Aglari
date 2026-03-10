import streamlit as st
import numpy as np
import pickle
import os
from PIL import Image

# Sayfa yapılandırması
st.set_page_config(
    page_title="CIFAR-10 k-NN Visualizer",
    page_icon="🖼️",
    layout="wide"
)

# Stil düzenlemeleri
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
    }
    .result-card {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

# CIFAR-10 Sınıf İsimleri
classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

def unpickle(file):
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict

@st.cache_data
def load_data():
    data_path = 'data_batch_1'
    if not os.path.exists(data_path):
        return None, None
    batch = unpickle(data_path)
    X = batch[b'data'].reshape(10000, 3, 32, 32).transpose(0, 2, 3, 1)
    Y = np.array(batch[b'labels'])
    return X, Y

# 1. VERİ SETİNİ YERELDEN YÜKLE
X, Y = load_data()

if X is None:
    st.error("Hata: 'data_batch_1' dosyası bulunamadı.")
    st.stop()

st.title("🖼️ CIFAR-10 k-NN Ödevi")
st.write("Bu uygulama, ödev gereksinimlerine uygun olarak lineer (adım adım) bir akışla çalışır.")

st.markdown("---")

# 2. ADIM: MESAFE METRİĞİ SEÇİMİ
st.subheader("1. Adım: Mesafe Metriği Seçimi")
metric_display = st.radio("Lütfen bir mesafe metriği seçiniz:", 
                         ["L1 (Manhattan Distance)", "L2 (Euclidean Distance)"],
                         index=0)
metric_choice = '1' if metric_display.startswith("L1") else '2'

# 3. ADIM: k DEĞERİ GİRİŞİ
st.subheader("2. Adım: k Değeri Girişi")
k_input = st.text_input("k değerini giriniz (Örn: 3, 5):", value="3")

# 4. ADIM: SINIFLANDIRMA GERÇEKLEŞTİR
st.subheader("3. Adım: Sınıflandırma")
if st.button("Sınıflandırmayı Başlat"):
    try:
        k = int(float(k_input.replace(',', '.')))
        
        # Rastgele bir test örneği seç (session_state ile sabit tutalım)
        if 'test_idx' not in st.session_state:
            st.session_state.test_idx = np.random.randint(5000, 5500)
        
        test_idx = st.session_state.test_idx
        sample_img = X[test_idx]
        sample_label = Y[test_idx]
        
        # 5. k-NN HESAPLA (Fonksiyonlara bölünmeden düz mantık)
        train_X_flat = X[:5000].reshape(5000, -1).astype("float32")
        sample_flat = sample_img.reshape(-1).astype("float32")
        
        with st.spinner("Hesaplanıyor..."):
            if metric_choice == '1':
                distances = np.sum(np.abs(train_X_flat - sample_flat), axis=1)
                metric_name = "L1 (Manhattan)"
            else:
                distances = np.sqrt(np.sum(np.square(train_X_flat - sample_flat), axis=1))
                metric_name = "L2 (Euclidean)"
            
            nearest_indices = np.argsort(distances)[:k]
            nearest_labels = Y[nearest_indices]
            predicted_label = np.bincount(nearest_labels).argmax()

        # 6. SONUÇLARI YAZDIR
        col1, col2 = st.columns(2)
        with col1:
            st.image(sample_img, caption="Test Edilen Örnek", use_container_width=True)
        with col2:
            st.write(f"**Test Index:** {test_idx}")
            st.write(f"**Kullanılan Metrik:** {metric_name}")
            st.write(f"**k Değeri:** {k}")
            st.write(f"**Gerçek Sınıf:** {classes[sample_label]} ({sample_label})")
            st.write(f"**Tahmin Edilen Sınıf:** {classes[predicted_label]} ({predicted_label})")
            
            if sample_label == predicted_label:
                st.success("Sonuç: DOĞRU TAHMİN! ✅")
            else:
                st.error("Sonuç: YANLIŞ TAHMİN. ❌")

        # Görsel Komşular
        st.write(f"En yakın {k} komşu:")
        neighbor_cols = st.columns(min(k, 10))
        for i in range(min(k, 10)):
            idx = nearest_indices[i]
            with neighbor_cols[i]:
                st.image(X[idx], caption=f"{classes[Y[idx]]}\n(d={distances[idx]:.1f})", use_container_width=True)

    except ValueError:
        st.warning("Lütfen geçerli bir k değeri giriniz.")

if st.button("🔄 Yeni Örnek ve Sıfırla"):
    st.session_state.clear()
    st.rerun()

st.sidebar.markdown("### CIFAR-10 Sınıf Listesi")
for i, name in enumerate(classes):
    st.sidebar.write(f"{i}: {name}")
