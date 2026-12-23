
import streamlit as st
import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import date, datetime
from PIL import Image

from modules.detector import ObjectDetector
from modules.weather_classifier import WeatherClassifier
from modules.database import save_result, get_history


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Edge AI Camera",
    page_icon="📷",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "datasets"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


# --------------------------------------------------
# THEME SETTINGS
# --------------------------------------------------

if "app_theme" not in st.session_state:
    st.session_state.app_theme = "Light"

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("📷 Edge AI Camera")
st.sidebar.caption("Person, Pet and Weather Detection")

theme = st.sidebar.radio(
    "🎨 Choose Appearance",
    ["Light Mode", "Dark Mode"],
    index=0 if st.session_state.app_theme == "Light" else 1
)

st.session_state.app_theme = (
    "Light" if theme == "Light Mode" else "Dark"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Image Detection",
        "Camera Capture",
        "Dataset Explorer",
        "Search by Date",
        "History"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("### 💡 Smart Vision")
st.sidebar.caption("Intelligent Image Analysis")
st.sidebar.caption("Visual Monitoring System")
st.sidebar.success("Application is running")


# --------------------------------------------------
# THEME CSS
# --------------------------------------------------

if st.session_state.app_theme == "Dark":
    background = "#111827"
    surface = "#1f2937"
    text_color = "#f9fafb"
    muted_color = "#cbd5e1"
    border_color = "#374151"
    card_color = "#263449"
else:
    background = "linear-gradient(135deg,#eef2ff,#fdf2f8,#ecfeff)"
    surface = "#ffffff"
    text_color = "#1e293b"
    muted_color = "#64748b"
    border_color = "#e2e8f0"
    card_color = "#ffffff"

st.markdown(
    f"""
    <style>
    .stApp {{
        background: {background};
        color: {text_color};
    }}

    h1, h2, h3, h4, p, label {{
        color: {text_color};
    }}

    [data-testid="stSidebar"] {{
        background-color: {surface};
    }}

    [data-testid="stMetric"] {{
        background-color: {surface};
        padding: 18px;
        border-radius: 14px;
        border: 1px solid {border_color};
    }}

    .feature-card {{
        background-color: {card_color};
        border: 1px solid {border_color};
        border-radius: 15px;
        padding: 20px;
        min-height: 135px;
        margin-bottom: 12px;
    }}

    .feature-card h3 {{
        color: {text_color};
        font-size: 19px;
    }}

    .feature-card p {{
        color: {muted_color};
        font-size: 14px;
    }}

    .welcome-card {{
        background: linear-gradient(120deg,#4f46e5,#9333ea,#db2777);
        padding: 30px;
        border-radius: 18px;
        margin-bottom: 22px;
    }}

    .welcome-card h1 {{
        color: white !important;
        font-size: 29px;
    }}

    .welcome-card p {{
        color: white !important;
        font-size: 16px;
    }}

    .section-title {{
        font-size: 23px;
        font-weight: 700;
        margin-top: 22px;
        margin-bottom: 15px;
        color: {text_color};
    }}
    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# LOAD AI MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():
    detector = ObjectDetector()
    weather = WeatherClassifier()
    return detector, weather


try:
    detector, weather = load_models()
    models_loaded = True
except Exception as e:
    detector = None
    weather = None
    models_loaded = False
    st.error(f"Model loading error: {e}")


# --------------------------------------------------
# DATASET HELPERS
# --------------------------------------------------

def get_media_files():
    images = []
    videos = []

    if not DATASET_DIR.exists():
        return images, videos

    for path in DATASET_DIR.rglob("*"):
        if not path.is_file():
            continue

        if any(
            part.lower() in {"__pycache__", ".git", "venv"}
            for part in path.parts
        ):
            continue

        if path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path)

        elif path.suffix.lower() in VIDEO_EXTENSIONS:
            videos.append(path)

    return images, videos


def get_category(path):
    path_text = str(path).lower()

    if "weather" in path_text:
        return "Weather"

    if "person" in path_text or "human" in path_text:
        return "Person"

    if "cats_dogs" in path_text or "cats" in path_text or "dogs" in path_text:
        return "Cats and Dogs"

    return "Other"


def get_file_date(path):
    return datetime.fromtimestamp(
        path.stat().st_mtime
    ).date()


# --------------------------------------------------
# DETECTION FUNCTION
# --------------------------------------------------

def display_results(image):
    if not models_loaded:
        st.error("AI models are not available. Check model files and dependencies.")
        return

    image_array = np.array(image.convert("RGB"))
    bgr_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)

    st.subheader("🔍 Object Detection")

    try:
        annotated, detections = detector.detect(
            bgr_image,
            conf=0.25
        )

        result_rgb = cv2.cvtColor(
            annotated,
            cv2.COLOR_BGR2RGB
        )

        st.image(
            result_rgb,
            caption="YOLOv8n Detection Result",
            use_container_width=True
        )

        st.subheader("🐾 Detection Details")

        if detections:
            st.success(f"{len(detections)} object(s) detected.")

            st.dataframe(
                pd.DataFrame(detections),
                use_container_width=True
            )
        else:
            st.info("No supported person or pet objects detected.")

    except Exception as e:
        st.error(f"Object detection failed: {e}")
        detections = []

    st.subheader("🌦️ Weather Detection")

    weather_label = "Unavailable"
    weather_score = 0.0

    if weather is not None and weather.is_ready:
        try:
            weather_label, weather_score = weather.predict(image)

            st.success(
                f"Weather: {weather_label} | Confidence: {weather_score:.2f}%"
            )

        except Exception as e:
            st.error(f"Weather prediction failed: {e}")
    else:
        st.warning("Weather model is not ready.")

    try:
        save_result(
            detections,
            weather_label,
            weather_score
        )
    except Exception as e:
        st.warning(f"Could not save detection history: {e}")


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown(
    """
    <div class="welcome-card">
        <h1>📷 EDGE AI CAMERA FOR REAL-TIME PERSON AND PET DETECTION</h1>
        <p>Using Raspberry Pi with Weather Detection</p>
        <p>Intelligent real-time visual monitoring system</p>
    </div>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.markdown(
        '<div class="section-title">📊 Project Dashboard</div>',
        unsafe_allow_html=True
    )

    images, videos = get_media_files()

    total_images = len(images)
    total_videos = len(videos)
    total_files = total_images + total_videos

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Images", f"{total_images:,}")

    with col2:
        st.metric("Total Videos", f"{total_videos:,}")

    with col3:
        st.metric("Total Media Files", f"{total_files:,}")

    st.markdown(
        '<div class="section-title">🤖 AI System Overview</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="feature-card">
                <h3>🐕 Object Detection</h3>
                <p>YOLOv8n model for real-time person,
                cat and dog detection.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="feature-card">
                <h3>🌦️ Weather Detection</h3>
                <p>MobileNetV2 model for Cloudy, Rain,
                Shine and Sunrise classification.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="feature-card">
                <h3>📷 Camera Monitoring</h3>
                <p>Capture images and analyse visual
                information using AI.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="feature-card">
                <h3>📁 Media Management</h3>
                <p>Explore images and videos and
                search media by date.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="section-title">⚙️ System Status</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        if models_loaded:
            st.success("YOLOv8n model loaded")
        else:
            st.error("Object detection model unavailable")

    with col2:
        if weather is not None and weather.is_ready:
            st.success("MobileNetV2 weather model ready")
        else:
            st.warning("Weather model unavailable")


# --------------------------------------------------
# IMAGE DETECTION
# --------------------------------------------------

elif page == "Image Detection":

    st.header("🖼️ Image Detection")

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        if st.button("🔍 Detect Person, Pet and Weather", type="primary"):
            display_results(image)


# --------------------------------------------------
# CAMERA CAPTURE
# --------------------------------------------------

elif page == "Camera Capture":

    st.header("📷 Camera Capture")

    camera_image = st.camera_input("Take a picture")

    if camera_image is not None:
        image = Image.open(camera_image).convert("RGB")

        st.image(
            image,
            caption="Captured Image",
            use_container_width=True
        )

        if st.button("🔍 Analyse Captured Image", type="primary"):
            display_results(image)


# --------------------------------------------------
# DATASET EXPLORER
# --------------------------------------------------

elif page == "Dataset Explorer":

    st.header("📁 Dataset Explorer")

    images, videos = get_media_files()

    st.write(f"Available images: **{len(images)}**")
    st.write(f"Available videos: **{len(videos)}**")

    media_type = st.radio(
        "Select media type",
        ["Images", "Videos"],
        horizontal=True
    )

    if media_type == "Images":

        if not images:
            st.warning("No dataset images found.")
        else:
            image_options = [
                str(path.relative_to(DATASET_DIR))
                for path in images
            ]

            selected = st.selectbox(
                "Choose an image",
                image_options
            )

            selected_path = DATASET_DIR / selected

            image = Image.open(selected_path).convert("RGB")

            st.image(
                image,
                caption=selected,
                use_container_width=True
            )

            st.write(f"Category: **{get_category(selected_path)}**")
            st.write(f"File date: **{get_file_date(selected_path)}**")

            if st.button("Analyse Selected Image"):
                display_results(image)

    else:

        if not videos:
            st.warning("No dataset videos found.")
        else:
            video_options = [
                str(path.relative_to(DATASET_DIR))
                for path in videos
            ]

            selected_video = st.selectbox(
                "Choose a video",
                video_options
            )

            video_path = DATASET_DIR / selected_video

            st.video(str(video_path))

            st.write(f"Category: **{get_category(video_path)}**")
            st.write(f"File date: **{get_file_date(video_path)}**")


# --------------------------------------------------
# SEARCH BY DATE
# --------------------------------------------------

elif page == "Search by Date":

    st.header("📅 Search Media by Date")

    images, videos = get_media_files()
    all_media = images + videos

    selected_date = st.date_input(
        "Select a date",
        value=date.today()
    )

    matching_files = []

    for path in all_media:
        try:
            if get_file_date(path) == selected_date:
                matching_files.append(path)
        except OSError:
            continue

    st.write(f"Results found: **{len(matching_files)}**")

    if matching_files:

        for path in matching_files:

            relative_path = path.relative_to(DATASET_DIR)

            with st.expander(str(relative_path)):

                if path.suffix.lower() in IMAGE_EXTENSIONS:
                    image = Image.open(path).convert("RGB")
                    st.image(image, use_container_width=True)

                    if st.button(
                        "Analyse this image",
                        key=f"date_{path}"
                    ):
                        display_results(image)

                elif path.suffix.lower() in VIDEO_EXTENSIONS:
                    st.video(str(path))

    else:
        st.info("No media files found for the selected date.")

    st.caption(
        "Note: Date search uses the file's last modified date, "
        "not necessarily its original camera capture date."
    )


# --------------------------------------------------
# HISTORY
# --------------------------------------------------

elif page == "History":

    st.header("📜 Detection History")

    try:
        history = get_history()

        if history is None or len(history) == 0:
            st.info("No detection history available yet.")

        elif isinstance(history, pd.DataFrame):
            st.dataframe(
                history,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.dataframe(
                pd.DataFrame(history),
                use_container_width=True,
                hide_index=True
            )

    except Exception as e:
        st.error(f"Unable to load history: {e}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:12px;">
        <p>📷 Edge AI Camera | Person, Pet and Weather Detection</p>
        <p>Intelligent Visual Monitoring System</p>
    </div>
    """,
    unsafe_allow_html=True
)
