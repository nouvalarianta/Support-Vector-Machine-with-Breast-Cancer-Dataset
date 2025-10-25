import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

with open("svm_models.pkl", "rb") as file:
    svm_models = pickle.load(file)

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

with open("evaluation.pkl", "rb") as file:
    evaluation = pickle.load(file)

data = pd.read_csv("data.csv")
data = data.loc[:, ~data.columns.str.contains('^Unnamed')]

if 'id' in data.columns:
    data = data.drop('id', axis=1)
    
feature_columns = data.drop('diagnosis', axis=1).columns.tolist()

st.sidebar.title("📊 Navigasi Aplikasi")
menu = st.sidebar.radio(
    "Pilih Halaman:",
    ("🔮 Prediksi (Input & Output)", "📈 Evaluasi Model")
)

if menu == "🔮 Prediksi (Input & Output)":
    st.title("🔮 Prediksi Diagnosis Menggunakan Model SVM")
    st.write("Masukkan data fitur secara manual atau upload file CSV untuk melakukan prediksi.")

    uploaded_file = st.file_uploader("Upload file CSV (harus memiliki kolom fitur yang sama)", type=["csv"])

    if uploaded_file:
        input_df = pd.read_csv(uploaded_file)
        st.write("### Data yang diupload:")
        st.dataframe(input_df)
    else:
        st.write("### Input Manual")
        input_data = []
        col1, col2 = st.columns(2)
        for i, feature in enumerate(feature_columns):
            if i % 2 == 0:
                with col1:
                    val = st.number_input(f"{feature}", value=float(data[feature].mean()))
            else:
                with col2:
                    val = st.number_input(f"{feature}", value=float(data[feature].mean()))
            input_data.append(val)

        input_df = pd.DataFrame([input_data], columns=feature_columns)

    if st.button("🔍 Jalankan Prediksi"):
        scaled_input = scaler.transform(input_df)

        st.subheader("Hasil Prediksi per Kernel")
        results = {}
        for kernel, model in svm_models.items():
            pred = model.predict(scaled_input)
            label = "Malignant" if pred[0] == 1 else "Benign"
            results[kernel] = label

        result_df = pd.DataFrame(list(results.items()), columns=["Kernel", "Prediksi"])
        st.dataframe(result_df)

        st.success(f"Hasil akhir berdasarkan kernel RBF: **{results['rbf']}**")

        st.write("💡 Catatan: Label `1` = Malignant, `0` = Benign")

elif menu == "📈 Evaluasi Model":
    st.title("📈 Evaluasi Kinerja Model SVM")
    st.write("Berikut hasil evaluasi tiap kernel berdasarkan metrik akurasi, presisi, recall, dan F1-score.")

    results = pd.DataFrame(evaluation["results"]).T
    st.dataframe(results)

    st.subheader("📊 Grafik Perbandingan Metrik")
    fig, ax = plt.subplots(figsize=(8, 4))
    results.plot(kind="bar", ax=ax)
    plt.title("Perbandingan Metrik Evaluasi Tiap Kernel")
    plt.ylabel("Nilai Skor")
    plt.xticks(rotation=0)
    st.pyplot(fig)

    st.subheader("🔢 Confusion Matrix Tiap Kernel")
    for kernel, cm in evaluation["conf_matrices"].items():
        st.write(f"### Kernel: {kernel}")
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)
