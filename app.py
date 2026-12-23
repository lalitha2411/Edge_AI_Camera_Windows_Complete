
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
# THEME
# --------------------------------------------------

if "theme" not in st.session_state:
    st.session_state.theme = "Light Mode"

with st.sidebar:
    st.markdown("## ⚙️ Settings")

    theme = st.radio(
        "Choose Appearance",
        ["Light Mode", "Dark Mode"],
        index=0 if st.session_state.theme == "Light Mode" else 1
    )

    st.session_state.theme = theme


if theme == "Light Mode":
    background = "linear-gradient(135deg, #eaf4ff, #fff0f6, #effff5)"
    card_background = "linear-gradient(135deg, #ffffff, #e9f3ff)"
    text_color = "#20304a"
    heading_color = "#2457a6"
    border_color = "#c9ddff"
    sidebar_background = "#f2f7ff"
else:
    background = "linear-gradient(135deg, #101827, #17243b)"
    card_background = "linear-gradient(135deg, #202e45, #293b59)"
    text_color = "#f1f5f9"
    heading_color = "#8fc5ff"
    border_color = "#405779"
    sidebar_background = "#17243b"


st.markdown(
    f"""
    <style>
    .stApp {{
        background: {background};
        color: {text_color};
    }}

    [data-testid="stSidebar"] {{
        background: {sidebar_background};
    }}

    h1, h2, h3 {{
        color: {heading_color} !important;
    }}

    .hero-card {{
        background: {card_background};
        border: 1px solid {border_color};
        border-radius: 20px;
        padding: 28px;
        margin-bottom: 20px;
        box-shadow: 0 5px 18px rgba(50, 100, 180, 0.12);
    }}

    .feature-card {{
        background: {card_background};
        border: 1px solid {border_color};
        border-radius: 16px;
        padding: 20px;
        min-height: 150px;
        margin-bottom: 12px;
        box-shadow: 0 4px 12px rgba(50, 100, 180, 0.10);
    }}

    .feature-card h3 {{
        color: {heading_color} !important;
        margin-top: 0;
    }}

    .feature-card p {{
        color: {text_color};
    }}

    .status-card {{
        background: {card_background};
        border: 1px solid {border_color};
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 10px;
    }}

    .stButton button {{
        border-radius: 10px;
        font-weight: 600;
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
    weather_classifier = WeatherClassifier()
    return detector, weather_classifier


try:
    detector, weather = load_models()
    models_loaded = True
    model_error = None
except Exception as e:
    detector = None
    weather = None
    models_loaded = False
    model_error = str(e)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_media_files():
    images = []
    videos = []

    if DATASET_DIR.exists():
        for file in DATASET_DIR.rglob("*"):
            if file.is_file():
                if file.suffix.lower() in IMAGE_EXTENSIONS:
                    images.append(file)
                elif file.suffix.lower() in VIDEO_EXTENSIONS:
                    videos.append(file)

    return images, videos


def get_category(file_path):
    path = str(file_path).lower()

    if "weather" in path:
        return "Weather"
    elif "person" in path or "human" in path:
        return "Person"
    elif "cats_dogs" in path or "cats" in path or "dogs" in path:
        return "Cats and Dogs"

    return "Other"


def get_file_date(file_path):
    timestamp = file_path.stat().st_mtime
    return datetime.fromtimestamp(timestamp).date()


def display_results(pil_image):
    if not models_loaded:
        st.error("AI models could not be loaded.")
        if model_error:
            st.code(model_error)
        return

    image_rgb = np.array(pil_image.convert("RGB"))
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    st.markdown("### 🔍 Object Detection")

    try:
        annotated_image, detections = detector.detect(
            image_bgr,
            conf=0.25
        )

        annotated_rgb = cv2.cvtColor(
            annotated_image,
            cv2.COLOR_BGR2RGB
        )

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Original Image**")
            st.image(pil_image, use_container_width=True)

        with col2:
            st.markdown("**Detection Output**")
            st.image(annotated_rgb, use_container_width=True)

        st.markdown("### 🐶 Detection Results")

        if detections:
            st.dataframe(
                pd.DataFrame(detections),
                use_container_width=True
            )
        else:
            st.info("No person or pet detected in this image.")

        st.markdown("### 🌦️ Weather Detection")

        if weather and weather.is_ready:
            try:
                weather_label, weather_score = weather.predict(pil_image)

                st.success(
                    f"Weather: {weather_label} | "
                    f"Confidence: {weather_score:.2f}%"
                )
            except Exception as e:
                weather_label = "Unavailable"
                weather_score = 0
                st.warning(f"Weather prediction failed: {e}")
        else:
            weather_label = "Unavailable"
            weather_score = 0
            st.warning("Weather model is not available.")

        try:
            save_result(
                detections,
                weather_label,
                weather_score
            )
            st.success("Detection result saved successfully.")
        except Exception as e:
            st.warning(f"Could not save detection history: {e}")

    except Exception as e:
        st.error(f"Detection failed: {e}")


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:
    st.markdown("---")
    st.markdown("## 📷 Edge AI Camera")

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Image Detection",
            "Camera Capture",
            "Dataset Explorer",
            "Search by Date",
            "History"
        ]
    )

    st.markdown("---")
    st.caption("Intelligent Visual Monitoring System")


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.markdown(
        """
        <div class="hero-card">
            <h1>📷 Edge AI Camera</h1>
            <h3>Real-Time Person and Pet Detection</h3>
            <p>
                Using Raspberry Pi with Weather Detection
            </p>
            <p>
                An intelligent visual monitoring system that combines
                YOLOv8n object detection and MobileNetV2 weather
                classification for real-time image analysis.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("## ✨ AI System Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="feature-card">
                <h3>🐶 Person and Pet Detection</h3>
                <p>
                    YOLOv8n identifies people, cats and dogs
                    from images and camera input.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="feature-card">
                <h3>🌦️ Weather Classification</h3>
                <p>
                    MobileNetV2 classifies weather conditions
                    into Cloudy, Rain, Shine and Sunrise.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    col3, col4 = st.columns(2)

    with col3:
        st.markdown(
            """
            <div class="feature-card">
                <h3>📸 Camera Monitoring</h3>
                <p>
                    Capture images and analyse them using
                    the integrated AI models.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col4:
        st.markdown(
            """
            <div class="feature-card">
                <h3>📊 Detection History</h3>
                <p>
                    View previously saved detection results
                    and explore available dataset files.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("## ⚙️ AI Model Status")

    status_col1, status_col2 = st.columns(2)

    with status_col1:
        st.markdown(
            """
            <div class="status-card">
                <h3>🔍 Object Detection</h3>
                <p>Model: YOLOv8n</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if models_loaded:
            st.success("Object detection model loaded.")
        else:
            st.error("Object detection model unavailable.")

    with status_col2:
        st.markdown(
            """
            <div class="status-card">
                <h3>🌤️ Weather Detection</h3>
                <p>Model: MobileNetV2</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if weather and weather.is_ready:
            st.success("Weather model ready.")
        else:
            st.warning("Weather model unavailable.")

    st.markdown("---")
    st.markdown(
        "<center>Edge AI Camera | Intelligent Visual Monitoring</center>",
        unsafe_allow_html=True
    )


# --------------------------------------------------
# IMAGE DETECTION
# --------------------------------------------------

elif page == "Image Detection":

    st.title("🖼️ Image Detection")
    st.write("Upload an image to detect people, cats and dogs.")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        st.markdown("### Uploaded Image")
        st.image(image, use_container_width=True)

        if st.button("🚀 Start Detection"):
            display_results(image)


# --------------------------------------------------
# CAMERA CAPTURE
# --------------------------------------------------

elif page == "Camera Capture":

    st.title("📸 Camera Capture")
    st.write("Capture an image using your device camera.")

    camera_image = st.camera_input("Take a picture")

    if camera_image is not None:
        image = Image.open(camera_image).convert("RGB")

        st.markdown("### Captured Image")
        st.image(image, use_container_width=True)

        if st.button("🔍 Detect Objects"):
            display_results(image)


# --------------------------------------------------
# DATASET EXPLORER
# --------------------------------------------------

elif page == "Dataset Explorer":

    st.title("📂 Dataset Explorer")
    st.write("Explore images and videos available in the datasets folder.")

    images, videos = get_media_files()

    if not DATASET_DIR.exists():
        st.warning("The datasets folder is not available.")
    else:
        media_type = st.selectbox(
            "Select Media Type",
            ["Images", "Videos"]
        )

        if media_type == "Images":
            if images:
                category = st.selectbox(
                    "Select Category",
                    ["All", "Person", "Cats and Dogs", "Weather", "Other"]
                )

                filtered_images = images

                if category != "All":
                    filtered_images = [
                        file for file in images
                        if get_category(file) == category
                    ]

                st.write(f"Available images: {len(filtered_images)}")

                for file in filtered_images[:100]:
                    with st.expander(file.name):
                        try:
                            image = Image.open(file).convert("RGB")
                            st.image(image, use_container_width=True)
                            st.caption(f"Category: {get_category(file)}")
                        except Exception as e:
                            st.error(f"Unable to open image: {e}")
            else:
                st.info("No dataset images found.")

        else:
            if videos:
                st.write(f"Available videos: {len(videos)}")

                for file in videos:
                    with st.expander(file.name):
                        st.video(str(file))
            else:
                st.info("No dataset videos found.")


# --------------------------------------------------
# SEARCH BY DATE
# --------------------------------------------------

elif page == "Search by Date":

    st.title("📅 Search Media by Date")
    st.write("Find dataset images and videos using their file modification date.")

    selected_date = st.date_input(
        "Choose a date",
        value=date.today()
    )

    images, videos = get_media_files()
    all_files = images + videos

    matching_files = [
        file for file in all_files
        if get_file_date(file) == selected_date
    ]

    st.markdown(f"### 🔎 Results for {selected_date}")

    if matching_files:
        for file in matching_files:
            with st.expander(file.name):
                if file.suffix.lower() in IMAGE_EXTENSIONS:
                    try:
                        image = Image.open(file).convert("RGB")
                        st.image(image, use_container_width=True)
                    except Exception as e:
                        st.error(f"Unable to open image: {e}")
                else:
                    st.video(str(file))
    else:
        st.info("No media files found for this date.")


# --------------------------------------------------
# HISTORY
# --------------------------------------------------

elif page == "History":

    st.title("📚 Detection History")
    st.write("View previously saved detection records.")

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

