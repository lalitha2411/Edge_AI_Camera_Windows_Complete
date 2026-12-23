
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


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Edge AI Camera",
    page_icon="📷",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "datasets"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv"
}


# ==================================================
# 2. THEME SETTINGS
# ==================================================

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

    background = "linear-gradient(135deg, #dceaff, #fce4ec, #d9f5ed)"
    card_background = "linear-gradient(135deg, #ffffff, #e0ecff)"
    text_color = "#172554"
    heading_color = "#123b78"
    border_color = "#789bd2"
    sidebar_background = "#dce8f8"
    accent_color = "#2457c5"

else:

    background = "linear-gradient(135deg, #080f20, #111d35, #182641)"
    card_background = "linear-gradient(135deg, #1b2b47, #263b5c)"
    text_color = "#f1f5ff"
    heading_color = "#a9d3ff"
    border_color = "#526f9b"
    sidebar_background = "#111d35"
    accent_color = "#2879d0"


# ==================================================
# 3. CUSTOM CSS
# ==================================================

st.markdown(
    f"""
    <style>

    .stApp {{
        background: {background};
        color: {text_color};
    }}

    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
        color: {heading_color} !important;
        font-weight: 750 !important;
    }}

    .stApp p, .stApp li {{
        color: {text_color} !important;
    }}

    [data-testid="stSidebar"] {{
        background: {sidebar_background};
        border-right: 1px solid {border_color};
    }}

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {{
        color: {text_color} !important;
    }}

    .hero-card {{
        background: {card_background};
        border: 2px solid {border_color};
        border-radius: 20px;
        padding: 30px;
        margin-bottom: 24px;
        box-shadow: 0 7px 20px rgba(20, 50, 100, 0.18);
    }}

    .hero-card h1 {{
        color: {heading_color} !important;
        font-size: 36px;
    }}

    .hero-card h3 {{
        color: {accent_color} !important;
    }}

    .hero-card p {{
        color: {text_color} !important;
        font-size: 17px;
        line-height: 1.7;
    }}

    .feature-card {{
        background: {card_background};
        border: 2px solid {border_color};
        border-radius: 17px;
        padding: 22px;
        min-height: 155px;
        margin-bottom: 15px;
        box-shadow: 0 5px 15px rgba(20, 50, 100, 0.14);
    }}

    .feature-card h3 {{
        color: {heading_color} !important;
        font-size: 21px;
    }}

    .feature-card p {{
        color: {text_color} !important;
        font-size: 15px;
        line-height: 1.6;
    }}

    .status-card {{
        background: {card_background};
        border: 2px solid {border_color};
        border-radius: 15px;
        padding: 18px;
        margin-bottom: 12px;
    }}

    .status-card h3, .status-card p {{
        color: {text_color} !important;
    }}

    .stButton button {{
        background: {accent_color};
        color: #ffffff !important;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        padding: 9px 18px;
    }}

    .stButton button:hover {{
        background: #173d82;
        color: #ffffff !important;
    }}

    [data-testid="stExpander"] {{
        background: {card_background};
        border: 1px solid {border_color};
        border-radius: 12px;
    }}

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {{
        color: {text_color} !important;
    }}

    [data-testid="stFileUploader"] {{
        background: {card_background};
        border: 1px dashed {border_color};
        border-radius: 12px;
        padding: 12px;
    }}

    [data-testid="stFileUploader"] * {{
        color: {text_color} !important;
    }}

    [data-testid="stDataFrame"] {{
        border: 1px solid {border_color};
        border-radius: 10px;
    }}

    [data-testid="stRadio"] label {{
        color: {text_color} !important;
    }}

    .footer {{
        text-align: center;
        color: {text_color};
        padding: 20px;
        font-size: 14px;
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 4. LOAD AI MODELS
# ==================================================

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


# ==================================================
# 5. HELPER FUNCTIONS
# ==================================================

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

    return datetime.fromtimestamp(
        file_path.stat().st_mtime
    ).date()


# ==================================================
# 6. DETECTION FUNCTION
# ==================================================

def display_results(pil_image):

    if not models_loaded:

        st.error("AI models could not be loaded.")

        if model_error:
            st.code(model_error)

        return

    image_rgb = np.array(
        pil_image.convert("RGB")
    )

    image_bgr = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2BGR
    )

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
            st.image(
                pil_image,
                use_container_width=True
            )

        with col2:
            st.markdown("**Detection Output**")
            st.image(
                annotated_rgb,
                use_container_width=True
            )

        st.markdown("### 🐶 Detection Results")

        if detections:

            st.dataframe(
                pd.DataFrame(detections),
                use_container_width=True
            )

        else:
            st.info(
                "No person or pet detected in this image."
            )

        st.markdown("### 🌦️ Weather Detection")

        weather_label = "Unavailable"
        weather_score = 0

        if weather and weather.is_ready:

            try:

                weather_label, weather_score = weather.predict(
                    pil_image
                )

                st.success(
                    f"Weather: {weather_label} | "
                    f"Confidence: {weather_score:.2f}%"
                )

            except Exception as e:
                st.warning(
                    f"Weather prediction failed: {e}"
                )

        else:
            st.warning(
                "Weather model is not available."
            )

        try:

            save_result(
                detections,
                weather_label,
                weather_score
            )

            st.success(
                "Detection result saved successfully."
            )

        except Exception as e:
            st.warning(
                f"Could not save detection history: {e}"
            )

    except Exception as e:
        st.error(
            f"Detection failed: {e}"
        )


# ==================================================
# 7. SIDEBAR NAVIGATION
# ==================================================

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
    st.caption(
        "Intelligent Visual Monitoring System"
    )


# ==================================================
# 8. HOME PAGE
# ==================================================

if page == "Home":

    st.markdown(
        """
        <div class="hero-card">
            <h1>📷 Edge AI Camera</h1>
            <h3>Real-Time Person and Pet Detection</h3>
            <p>Using Raspberry Pi with Weather Detection</p>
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
        """
        <div class="footer">
            Edge AI Camera | Intelligent Visual Monitoring System
        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# 9. IMAGE DETECTION
# ==================================================

elif page == "Image Detection":

    st.title("🖼️ Image Detection")

    st.write(
        "Upload an image to detect people, cats and dogs."
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        key="image_detection_upload"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.markdown("### Uploaded Image")

        st.image(
            image,
            use_container_width=True
        )

        if st.button(
            "🚀 Start Detection",
            key="start_image_detection"
        ):
            display_results(image)


# ==================================================
# 10. CAMERA CAPTURE
# ==================================================

elif page == "Camera Capture":

    st.title("📸 Camera Capture")

    st.write(
        "Capture an image using your device camera."
    )

    camera_image = st.camera_input(
        "Take a picture"
    )

    if camera_image is not None:

        image = Image.open(
            camera_image
        ).convert("RGB")

        st.markdown("### Captured Image")

        st.image(
            image,
            use_container_width=True
        )

        if st.button(
            "🔍 Detect Objects",
            key="camera_detection"
        ):
            display_results(image)


# ==================================================
# 11. DATASET EXPLORER
# ==================================================

elif page == "Dataset Explorer":

    st.title("📂 Dataset Explorer")

    st.write(
        "Upload and explore your dataset images and videos."
    )

    st.markdown("### 📤 Upload Dataset")

    uploaded_files = st.file_uploader(
        "Choose images or videos",
        type=[
            "jpg", "jpeg", "png", "bmp", "webp",
            "mp4", "avi", "mov", "mkv"
        ],
        accept_multiple_files=True,
        key="dataset_upload"
    )

    if uploaded_files:

        st.success(
            f"{len(uploaded_files)} file(s) uploaded successfully!"
        )

        media_type = st.selectbox(
            "Select Media Type",
            ["All Files", "Images", "Videos"]
        )

        for index, file in enumerate(uploaded_files):

            extension = Path(file.name).suffix.lower()

            if extension in IMAGE_EXTENSIONS:

                if media_type in ["All Files", "Images"]:

                    with st.expander(
                        f"🖼️ {file.name}"
                    ):

                        try:

                            image = Image.open(
                                file
                            ).convert("RGB")

                            st.image(
                                image,
                                use_container_width=True
                            )

                            if st.button(
                                "🔍 Detect Objects",
                                key=f"dataset_detect_{index}"
                            ):
                                display_results(image)

                        except Exception as e:

                            st.error(
                                f"Unable to open image: {e}"
                            )

            elif extension in VIDEO_EXTENSIONS:

                if media_type in ["All Files", "Videos"]:

                    with st.expander(
                        f"🎥 {file.name}"
                    ):

                        st.video(
                            file.getvalue()
                        )

    else:

        st.info(
            "No files uploaded yet. Upload your dataset images or videos above."
        )

    # Existing local dataset, if available

    st.markdown("---")
    st.markdown("### 📁 Local Dataset Files")

    images, videos = get_media_files()

    if DATASET_DIR.exists():

        local_type = st.selectbox(
            "Select Local Dataset Type",
            ["Images", "Videos"],
            key="local_dataset_type"
        )

        if local_type == "Images":

            if images:

                category = st.selectbox(
                    "Select Category",
                    [
                        "All",
                        "Person",
                        "Cats and Dogs",
                        "Weather",
                        "Other"
                    ]
                )

                filtered_images = images

                if category != "All":

                    filtered_images = [
                        file for file in images
                        if get_category(file) == category
                    ]

                st.write(
                    f"Available images: {len(filtered_images)}"
                )

                for file in filtered_images[:100]:

                    with st.expander(file.name):

                        try:

                            image = Image.open(
                                file
                            ).convert("RGB")

                            st.image(
                                image,
                                use_container_width=True
                            )

                        except Exception as e:

                            st.error(
                                f"Unable to open image: {e}"
                            )

            else:
                st.info("No local dataset images found.")

        else:

            if videos:

                for file in videos:

                    with st.expander(file.name):
                        st.video(str(file))

            else:
                st.info("No local dataset videos found.")

    else:

        st.info(
            "The local datasets folder is not available. "
            "You can still upload and explore files above."
        )


# ==================================================
# 12. SEARCH BY DATE
# ==================================================

elif page == "Search by Date":

    st.title("📅 Search Media by Date")

    st.write(
        "Find local dataset images and videos using their file modification date."
    )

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

    st.markdown(
        f"### 🔎 Results for {selected_date}"
    )

    if matching_files:

        for file in matching_files:

            with st.expander(file.name):

                if file.suffix.lower() in IMAGE_EXTENSIONS:

                    try:

                        image = Image.open(
                            file
                        ).convert("RGB")

                        st.image(
                            image,
                            use_container_width=True
                        )

                    except Exception as e:

                        st.error(
                            f"Unable to open image: {e}"
                        )

                else:

                    st.video(str(file))

    else:

        st.info(
            "No local media files found for this date."
        )


# ==================================================
# 13. DETECTION HISTORY
# ==================================================

elif page == "History":

    st.title("📚 Detection History")

    st.write(
        "View previously saved detection records."
    )

    try:

        history = get_history()

        if history is None or len(history) == 0:

            st.info(
                "No detection history available yet."
            )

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

        st.error(
            f"Unable to load history: {e}"
        )

