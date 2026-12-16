 import streamlit as st, pickle as pkl, numpy as np, zipfile, os, tensorflow as tf
from PIL import Image
from sklearn.neighbors import NearestNeighbors
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.layers import GlobalMaxPool2D

if not os.path.exists("images"): zipfile.ZipFile("images.zip").extractall()

features, filenames = pkl.load(open("Images_features.pkl", "rb")), pkl.load(open("filenames.pkl", "rb"))
model = tf.keras.Sequential([ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3)), GlobalMaxPool2D()])
knn = NearestNeighbors(n_neighbors=6, algorithm="brute", metric="euclidean").fit(features)

st.title("Moda Öneri Sistemi")
if f := st.file_uploader("Görsel seçin", type=["jpg", "png", "jpeg"]):
    img = Image.open(f).convert("RGB")
    st.image(img, width=200)
    feat = model.predict(preprocess_input(np.expand_dims(np.array(img.resize((224, 224))), 0))).flatten()
    _, idx = knn.kneighbors([feat / np.linalg.norm(feat)])
    st.image(list(np.array(filenames)[idx[0][1:6]]), width=130)
