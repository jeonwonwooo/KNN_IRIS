import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="Aplikasi Iris & Profil", layout="centered", page_icon="🌸")
st.sidebar.title("Navigasi")
menu = st.sidebar.selectbox("Pilih Halaman:", ["Aplikasi", "Profil"])

# HALAMAN 1: APLIKASI
if menu == "Aplikasi":
    try:
        model = joblib.load('knn_iris_model.pkl')
    except Exception as e:
        st.error("Model tidak ditemukan! Pastikan 'knn_iris_model.pkl' ada di folder yang sama.")
        model = None

    nama_bunga = {
        0: 'Iris-setosa',
        1: 'Iris-versicolor',
        2: 'Iris-virginica'
    }

    st.title('🌸 Klasifikasi Bunga Iris')
    st.write('Silakan ketikkan nilai fitur di panel samping untuk memprediksi jenis bunga.')

    st.sidebar.markdown("---")
    st.sidebar.header('Input Ukuran Bunga')
    
    sepal_length = st.sidebar.number_input('Panjang Sepal (cm)', min_value=0.0, max_value=10.0, value=5.0, step=0.1)
    sepal_width  = st.sidebar.number_input('Lebar Sepal (cm)', min_value=0.0, max_value=10.0, value=3.0, step=0.1)
    petal_length = st.sidebar.number_input('Panjang Petal (cm)', min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    petal_width  = st.sidebar.number_input('Lebar Petal (cm)', min_value=0.0, max_value=10.0, value=0.5, step=0.1)

    # Bagian Prediksi
    if st.button('Tebak Jenis Bunga!'):
        if model is not None:
            input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
            
            prediction = model.predict(input_data)
            hasil = nama_bunga[prediction[0]]
            
            st.success(f'Hasil Prediksi: **{hasil}**')
            
            if hasil == 'Iris-setosa':
                st.info("Karakteristik: Biasanya memiliki petal yang paling kecil.")
            elif hasil == 'Iris-versicolor':
                st.info("Karakteristik: Ukuran rata-rata di antara ketiga jenis.")
            else:
                st.info("Karakteristik: Biasanya memiliki ukuran petal yang paling besar dan lebar.")

# HALAMAN 2: PROFIL
elif menu == "Profil":
    st.title("👤 Profil Pengembang")
    st.markdown("---")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.image("https://api.dicebear.com/7.x/avataaars/svg?seed=Programmer", width=200)
        
    with col2:
        st.subheader("Data Diri")
        st.write("**Nama Lengkap:** Syarivatun Nisa'I Nur Aulia")
        st.write("**Kelas:** XI SIJA 2")
        st.write("**Tentang Saya:**")
        st.info("Halo! Salam kenal! Saya adalah seorang pelajar yang sangat tertarik dengan dunia data science dan machine learning. Saya senang belajar hal baru, terutama yang berkaitan dengan teknologi dan pemrograman.")
        
        st.markdown("---")