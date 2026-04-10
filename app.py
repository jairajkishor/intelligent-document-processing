import streamlit as st
from src.ocr import extract_text
from src.extractor import extract_fields
from src.predict import predict
from PIL import Image
import tempfile

st.title("📄 Intelligent Document Processing")

uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded_file.read())
        path = tmp.name

    image = Image.open(path)
    st.image(image)

    text = extract_text(path)
    st.subheader("Extracted Text")
    st.write(text)

    doc_type = predict(text)
    st.subheader("Document Type")
    st.success(doc_type)

    fields = extract_fields(text)
    st.subheader("Extracted Fields")
    st.json(fields)