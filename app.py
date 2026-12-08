import pickle
import streamlit as st
import cv2
from PIL import Image
import numpy as np
with open(r"C:\Users\spred\Documents\files\Mnist.pkl",'rb') as f:
    model = pickle.load(f)
st.title(":red[Digit Detector: An ML-Based Web App]")
st.subheader(':green[Upload Your Handwritten Digit Image]')
uploaded_image = st.file_uploader("Upload image",type = ['jpg','jpeg','png'])
if uploaded_image is not None:
    st.image(uploaded_image,caption="your image",width=200)
    image = Image.open(uploaded_image).convert("L")
    ndarr = np.array(image)
    resize = cv2.resize(ndarr,(28,28))
    flat = resize.flatten()
    pred_img = model.predict([flat])[0]
    st.success("your uploaded digit is : "+ str(pred_img))
