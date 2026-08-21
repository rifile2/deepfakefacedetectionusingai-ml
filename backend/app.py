
# app.py
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image, ImageOps
import numpy as np
import io
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

# Settings
MODEL_PATH = "D:/deepfake-detection/backend/preprocessing/best_model_finetuned.keras"
INPUT_SIZE = (224, 224)
CLASSES = ['fake', 'real']
THRESHOLD = 0.40  # UI से भी बदल सकते हैं

@st.cache_resource
def load_keras_model():
    return load_model(MODEL_PATH)

def preprocess_image(pil_img):
    img = ImageOps.fit(pil_img.convert("RGB"), INPUT_SIZE, Image.Resampling.LANCZOS)
    arr = img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)

def predict_image(model, pil_img):
    batch = preprocess_image(pil_img)
    prob = float(model.predict(batch, verbose=0)[0][0])  # sigmoid prob for 'real' if trained that way
    # NOTE: आपकी ट्रेनिंग mapping के अनुसार adjust करें:
    # यदि prob = P(real), तो P(fake) = 1 - prob
    p_real = prob
    p_fake = 1.0 - prob
    return p_fake, p_real

def make_pdf_report(filename, verdict, p_fake, p_real, threshold):
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    y = height - 50
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, "Deepfake Detection Report")
    y -= 30
    c.setFont("Helvetica", 11)
    c.drawString(50, y, f"File: {filename}")
    y -= 20
    c.drawString(50, y, f"Decision Threshold: {threshold:.2f}")
    y -= 20
    c.drawString(50, y, f"Confidence (Fake): {p_fake*100:.2f}%")
    y -= 20
    c.drawString(50, y, f"Confidence (Real): {p_real*100:.2f}%")
    y -= 20
    c.drawString(50, y, f"Final Verdict: {verdict.upper()}")
    y -= 40
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(50, y, "Note: Confidence is model-derived and not legal forensic evidence.")
    c.showPage()
    c.save()
    pdf = buf.getvalue()
    buf.close()
    return pdf

st.title("Deepfake Detector")
st.caption("Upload an image/frame to detect Fake vs Real. Adjust threshold for decision control.")

model = load_keras_model()

col1, col2 = st.columns([3,2])
with col2:
    THRESHOLD = st.slider("Decision Threshold", 0.0, 1.0, 0.40, 0.01)

uploaded = st.file_uploader("Upload image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded)
    with col1:
        st.image(image, caption="Uploaded", use_container_width=True)

    p_fake, p_real = predict_image(model, image)
    # Decision rule: if P(fake) > THRESHOLD => fake else real
    verdict = "fake" if p_fake > THRESHOLD else "real"

    st.subheader("Confidence Scores")
    st.write(f"- Fake: {p_fake*100:.2f}%")
    st.write(f"- Real: {p_real*100:.2f}%")
    st.subheader("Final Verdict")
    st.write(f"{verdict.upper()}")

    pdf_bytes = make_pdf_report(uploaded.name, verdict, p_fake, p_real, THRESHOLD)
    st.download_button("Download Report (PDF)", data=pdf_bytes, file_name="deepfake_report.pdf", mime="application/pdf")


