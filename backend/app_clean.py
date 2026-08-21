import os
import io
import time
import random
import string
import tempfile
import smtplib
import numpy as np
import cv2
import streamlit as st
import tensorflow as tf
import keras
import firebase_admin
from firebase_admin import credentials, auth, firestore
from keras.utils import img_to_array   
from email.mime.text import MIMEText
from PIL import Image, ImageOps

from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

from streamlit_oauth import OAuth2Component

GOOGLE_CLIENT_ID = st.secrets["google"]["client_id"]
GOOGLE_CLIENT_SECRET = st.secrets["google"]["client_secret"]

oauth2 = OAuth2Component(
    GOOGLE_CLIENT_ID,
    GOOGLE_CLIENT_SECRET,
    "https://accounts.google.com/o/oauth2/v2/auth",
    "https://oauth2.googleapis.com/token"
)


# ---------------- Firebase Setup ----------------


if not firebase_admin._apps:
    cred = credentials.Certificate("firebase_key.json")
    firebase_admin.initialize_app(cred)
db = firestore.client()
    
# ---------------- Token Verify Function ----------------
def verify_firebase_token(id_token):
    try:
        decoded_token = auth.verify_id_token(id_token)
        return decoded_token
    except Exception as e:
        return None

# ---------------- UI tweaks ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: white;
}

.header-title {
    text-align:center;
    font-size:3rem;
    font-weight:800;
    background: linear-gradient(90deg, #00DBDE, #FC00FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 20px;
}

div.stButton > button {
    background: linear-gradient(90deg, #00DBDE, #FC00FF);
    color: white;
    border-radius: 12px;
    height: 3em;
    font-weight: bold;
    border: none;
    transition: 0.3s;
}

div.stButton > button:hover {
    transform: scale(1.05);
    box-shadow: 0 0 20px rgba(255,0,255,0.6);
}

[data-testid="stFileUploader"] {
    background-color: rgba(255,255,255,0.05);
    border-radius: 15px;
    padding: 15px;
}

[data-testid="stSlider"] {
    background-color: rgba(255,255,255,0.05);
    border-radius: 15px;
    padding: 10px;
}

.stMarkdown {
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- Auth config ----------------
ALLOWED_EMAILS = {}
ALLOWED_DOMAIN = None

OTP_RESEND_COOLDOWN = 30
OTP_EXPIRY_SECONDS = 300

# ---------------- Email OTP ------------------
def send_email_otp(to_email: str, otp: str) -> bool:
    try:
        cfg = st.secrets["email"]
        host = cfg.get("smtp_host", "smtp.gmail.com")
        port = int(cfg.get("smtp_port", 587))
        user = cfg["smtp_user"]
        password = cfg["smtp_pass"]
        from_email = cfg.get("from_email", user)
        from_name = cfg.get("from_name", "DeepFake App")

        subj = "Your DeepFake App OTP"
        body = f"Your OTP is: {otp}\nThis code will expire in {OTP_EXPIRY_SECONDS//60} minutes."

        msg = MIMEText(body)
        msg["Subject"] = subj
        msg["From"] = f"{from_name} <{from_email}>"
        msg["To"] = to_email

        server = smtplib.SMTP(host, port, timeout=15)
        server.starttls()
        server.login(user, password)
        server.sendmail(from_email, [to_email], msg.as_string())
        server.quit()
        return True
    except Exception as e:
        st.error(f"Failed to send OTP email: {e}")
        st.info("Hint: Ensure 2FA is ON and an App Password is set in secrets.toml.")
        return False

def generate_otp(n=6):
    return ''.join(random.choices(string.digits, k=n))

def start_auth_flow():
    st.session_state.auth_stage = "email"
    st.session_state.otp_code = None
    st.session_state.otp_time = None
    st.session_state.user_email = None
    st.session_state.is_authed = False
    st.session_state.last_otp_sent_ts = 0

def logout():
    for k in ["auth_stage", "otp_code", "otp_time", "user_email", "is_authed", "last_otp_sent_ts"]:
        if k in st.session_state:
            del st.session_state[k]

if "auth_stage" not in st.session_state:
    start_auth_flow()

# ---------------- Model ----------------------
MODEL_PATH = "D:/deepfake-detection/backend/preprocessing/best_model_finetuned.keras"
INPUT_SIZE = (224, 224)

@st.cache_resource
def load_keras_model():
    import keras
    return keras.models.load_model(MODEL_PATH)
def preprocess_image(pil_img):
    img = ImageOps.fit(pil_img.convert("RGB"), INPUT_SIZE, Image.Resampling.LANCZOS)
    arr = img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)

def predict_image(model, pil_img):
    batch = preprocess_image(pil_img)
    prob = float(model.predict(batch, verbose=0)[0][0])  # assume prob = P(real)
    p_real = prob
    p_fake = 1.0 - prob
    return p_fake, p_real

def sample_video_frames(video_path, max_frames=24, every_n_sec=1.0):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if fps > 0 else 0
    frames = []
    if every_n_sec and duration > 0:
        timestamps = np.arange(0, duration, every_n_sec)
        if len(timestamps) > max_frames:
            idx = np.linspace(0, len(timestamps) - 1, max_frames).astype(int)
            timestamps = timestamps[idx]
        for t in timestamps:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
    else:
        step = max(1, total_frames // max_frames) if total_frames > 0 else 1
        for i in range(0, total_frames, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
            if len(frames) >= max_frames:
                break
    cap.release()
    return frames

def cv2_to_pil(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

def make_pdf_report(filename, verdict, threshold, agg_p_fake, agg_p_real, used_frames, per_frame=None):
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
    c.drawString(50, y, f"Frames Used: {used_frames}")
    y -= 20
    c.drawString(50, y, f"Average Confidence (Fake): {agg_p_fake*100:.2f}%")
    y -= 20
    c.drawString(50, y, f"Average Confidence (Real): {agg_p_real*100:.2f}%")
    y -= 20
    c.drawString(50, y, f"Final Verdict: {verdict.upper()}")
    if per_frame:
        y -= 30
        c.setFont("Helvetica-Bold", 12)
        c.drawString(50, y, "Per-frame summary (first 10):")
        y -= 18
        c.setFont("Helvetica", 10)
        for i, (pf, pr) in enumerate(per_frame[:10], start=1):
            c.drawString(50, y, f"Frame {i}: Fake {pf*100:.1f}%, Real {pr*100:.1f}%")
            y -= 14
            if y < 60:
                c.showPage()
                y = height - 50
                c.setFont("Helvetica", 10)
    y -= 20
    if y < 60:
        c.showPage()
        y = height - 50
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(50, y, "Note: Confidence is model-derived and not legal forensic evidence.")
    c.showPage()
    c.save()
    pdf = buf.getvalue()
    buf.close()
    return pdf

# ---------------- Header ---------------------
st.markdown('<div class="header-title">AI DeepFake Detection System</div>', unsafe_allow_html=True)
st.markdown("<center>Advanced Multi-Frame AI Analysis Engine</center>", unsafe_allow_html=True)
st.divider()
cols = st.columns([8, 2, 2])
with cols[1]:
    st.markdown("[Contact Us](mailto:ir423586@gmail.com)")
with cols[2]:
    if st.session_state.get("is_authed"):
        if st.button("Logout"):
            logout()
            st.rerun()
    else:
        if st.button("Login"):
            start_auth_flow()
            st.rerun()

st.divider()

# ---------------- Auth UI --------------------
if not st.session_state.get("is_authed"):

    st.subheader("Login")

    result = oauth2.authorize_button(
        name="Continue with Google",
        redirect_uri="http://localhost:8501",
        scope="openid email profile",
        key="google_login",
    )

    if result and "token" in result:
        user_info = result["token"]
        st.session_state["is_authed"] = True
        st.session_state["user_email"] = user_info.get("email")

    #  SAVE USER LOGIN TO FIRESTORE
        db.collection("users").document(user_info.get("email")).set({
            "email": user_info.get("email"),
            "last_login": firestore.SERVER_TIMESTAMP
    }, merge=True)

        st.success("Google Login Successful!")
        st.rerun()

    # ---------------- OTP LOGIN ----------------
    if st.session_state.auth_stage == "email":
        st.subheader("Sign in")
        email = st.text_input("Enter your email")

        if st.button("Send OTP"):
            if not email or "@" not in email:
                st.error("Please enter a valid email.")
            else:
                now = time.time()
                if now - st.session_state.get("last_otp_sent_ts", 0) < OTP_RESEND_COOLDOWN:
                    st.warning("Please wait before requesting another OTP.")
                    st.stop()

                email_lower = email.lower()

                if ALLOWED_DOMAIN and not email_lower.endswith("@" + ALLOWED_DOMAIN.lower()):
                    st.error(f"Only {ALLOWED_DOMAIN} emails are allowed.")
                    st.stop()

                if ALLOWED_EMAILS and email_lower not in {e.lower() for e in ALLOWED_EMAILS}:
                    st.error("Access denied.")
                    st.stop()

                otp = generate_otp()
                st.session_state.otp_code = otp
                st.session_state.otp_time = now
                st.session_state.user_email = email

                ok = send_email_otp(email, otp)

                if ok:
                    st.session_state.last_otp_sent_ts = now
                    st.session_state.auth_stage = "otp"
                    st.success("OTP sent.")
                    st.rerun()
                else:
                    st.error("Failed to send OTP.")

    elif st.session_state.auth_stage == "otp":
        st.subheader("Verify OTP")
        code = st.text_input("Enter OTP", max_chars=6)

        if st.button("Verify"):
            if not st.session_state.get("otp_code"):
                st.error("No OTP generated.")
            elif code == st.session_state.otp_code and time.time() - st.session_state.otp_time < OTP_EXPIRY_SECONDS:
                st.session_state.is_authed = True
                st.success("Logged in successfully.")
                st.rerun()
            else:
                st.error("Invalid or expired OTP.")

        if st.button("Back"):
            start_auth_flow()
            st.rerun()

    st.stop()
# ---------------- Main app (after login) ----
st.caption(f"Signed in as: {st.session_state.get('user_email','user')}")

# Threshold thoda high to save real videos
threshold = st.slider(
    "Decision Threshold (applied on P(fake))",
    0.0, 1.0, 0.65, 0.01, key="thr_main"
)

model = load_keras_model()

uploaded = st.file_uploader(
    "Upload image/video",
    type=["jpg", "jpeg", "png", "mp4", "mov", "avi", "mkv"]
)

if uploaded is not None:
    filename = uploaded.name
    lower = filename.lower()

    # -------- Image case --------
    if any(lower.endswith(ext) for ext in [".jpg", ".jpeg", ".png"]):
        image = Image.open(uploaded)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        p_fake, p_real = predict_image(model, image)
        verdict = "fake" if p_fake > threshold else "real"
        # 🔥 SAVE PREDICTION
        db.collection("predictions").add({
            "user_email": st.session_state.get("user_email"),
            "filename": filename,
            "verdict": verdict,
            "fake_probability": float(p_fake),
            "real_probability": float(p_real),
            "timestamp": firestore.SERVER_TIMESTAMP
        })


        st.subheader("Confidence")
        st.progress(int(p_fake*100))
        st.write(f"Fake Probability: {p_fake*100:.2f}%")

        st.progress(int(p_real*100))
        st.write(f"Real Probability: {p_real*100:.2f}%")
        st.subheader("Final Verdict")
        if verdict == "fake":
            st.markdown(
            f"<h2 style='color:#ff4b4b;text-align:center;'> FAKE DETECTED</h2>",
            unsafe_allow_html=True
        )
        else:
            st.markdown(
                f"<h2 style='color:#00ff9f;text-align:center;'> REAL AUTHENTIC</h2>",
                unsafe_allow_html=True
        )

        pdf_bytes = make_pdf_report(
            filename, verdict, threshold, p_fake, p_real,
            used_frames=1, per_frame=[(p_fake, p_real)]
        )
        st.download_button(
            "Download Report (PDF)",
            data=pdf_bytes,
            file_name="deepfake_report.pdf",
            mime="application/pdf"
        )

    # -------- Video case --------
    else:
        ext = os.path.splitext(lower)[1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(uploaded.read())
            video_path = tmp.name

        st.video(video_path)

        with st.spinner("🧠 AI Engine Analyzing Frames... Please Wait"):
            frames = sample_video_frames(video_path, max_frames=24, every_n_sec=1.0)
            per_frame_scores = []
            for f in frames:
                pil_img = cv2_to_pil(f)
                pf, pr = predict_image(model, pil_img)
                per_frame_scores.append((pf, pr))

        if not per_frame_scores:
            st.error("Could not extract frames from video. Try another file or convert to MP4 (H.264).")
        else:
            # Simple mean aggregation + debug
            p_fake_list = [pf for pf, _ in per_frame_scores]

# 75th percentile instead of mean
            avg_p_fake = float(np.percentile(p_fake_list, 75))
            avg_p_real = 1.0 - avg_p_fake

            st.write(f"Per-frame Fake min: {min(p_fake_list)*100:.2f}%")
            st.write(f"Per-frame Fake max: {max(p_fake_list)*100:.2f}%")

# Strong decision logic
            if max(p_fake_list) > 0.80:
                verdict = "fake"
            elif avg_p_fake > threshold:
                verdict = "fake"
            else:
                verdict = "real"
            # 🔥 SAVE VIDEO PREDICTION
            db.collection("predictions").add({
                "user_email": st.session_state.get("user_email"),
                "filename": filename,
                "verdict": verdict,
                "fake_probability": float(avg_p_fake),
                "real_probability": float(avg_p_real),
                "timestamp": firestore.SERVER_TIMESTAMP
            })

            st.subheader("Video Confidence (Aggregated)")
            st.write(f"- Frames used: {len(per_frame_scores)}")
            st.write(f"- Avg Fake (mean): {avg_p_fake*100:.2f}%")
            st.write(f"- Avg Real: {avg_p_real*100:.2f}%")
            st.subheader("Final Verdict")
            st.write(verdict.upper())

            pdf_bytes = make_pdf_report(
                filename, verdict, threshold, avg_p_fake, avg_p_real,
                used_frames=len(per_frame_scores), per_frame=per_frame_scores
            )
            st.download_button(
                "Download Report (PDF)",
                data=pdf_bytes,
                file_name="deepfake_report.pdf",
                mime="application/pdf"
            )
