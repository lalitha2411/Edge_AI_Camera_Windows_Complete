
import streamlit as st
import cv2
import numpy as np

from pathlib import Path
from PIL import Image
from datetime import date, datetime

from modules.detector import ObjectDetector
from modules.weather_classifier import WeatherClassifier
from modules.database import save_result, get_history


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Edge AI Camera - Person, Pet and Weather Detection",
    page_icon="📷",
    layout="wide",
    initial_sidebar_state="expanded"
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
# 2. THEME INITIALIZATION
# ==================================================

if "app_theme" not in st.session_state:
    st.session_state.app_theme = "Light"


# ==================================================
# 3. SIDEBAR
# ==================================================

st.sidebar.markdown(
    """
    <h1 style="text-align:center;">🚀 Smart Vision</h1>
    <p style="text-align:center;">
        Intelligent Visual Monitoring
    </p>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

theme = st.sidebar.radio(
    "🎨 Choose Appearance",
    ["☀️ Light Mode", "🌙 Dark Mode"],
    index=(
        0 if st.session_state.app_theme == "Light"
        else 1
    )
)

st.session_state.app_theme = (
    "Light" if theme == "☀️ Light Mode"
    else "Dark"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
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


# ==================================================
# 4. LIGHT AND DARK THEME
# ==================================================

if st.session_state.app_theme == "Dark":

    background = "#111827"
    surface = "#1f2937"
    text_color = "#f9fafb"
    muted_color = "#cbd5e1"
    border_color = "#374151"

else:

    background = "linear-gradient(135deg,#eef2ff,#fdf2f8,#ecfeff)"
    surface = "#ffffff"
    text_color = "#1e293b"
    muted_color = "#64748b"
    border_color = "#e2e8f0"


st.markdown(f"""
<style>

.stApp {{
    background: {background};
    color: {text_color};
}}

[data-testid="stSidebar"] {{
    background: linear-gradient(
        180deg,#312e81,#6d28d9,#9333ea
    );
}}

[data-testid="stSidebar"] * {{
    color: white !important;
}}

h1, h2, h3, h4, p, label {{
    color: {text_color};
}}

.main-heading {{
    font-size: 32px;
    font-weight: 850;
    text-align: center;
    color: #8b5cf6;
    padding: 12px 5px;
    line-height: 1.4;
}}

.sub-heading {{
    text-align: center;
    color: {muted_color};
    font-size: 18px;
    margin-bottom: 25px;
}}

.welcome-card {{
    background: linear-gradient(
        120deg,#4338ca,#7c3aed,#db2777
    );
    padding: 30px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 6px 20px rgba(79,70,229,0.2);
}}

.welcome-card h1,
.welcome-card h2,
.welcome-card p {{
    color: white !important;
}}

.metric-card {{
    padding: 22px;
    border-radius: 17px;
    text-align: center;
    box-shadow: 0 4px 15px rgba(0,0,0,0.12);
}}

.feature-card {{
    background: {surface};
    padding: 22px;
    border-radius: 16px;
    margin-bottom: 15px;
    border: 1px solid {border_color};
    border-left: 5px solid #8b5cf6;
    min-height: 130px;
}}

.feature-card h3 {{
    color: #a78bfa !important;
}}

.feature-card p {{
    color: {muted_color} !important;
}}

[data-testid="stMetric"] {{
    background: {surface};
    padding: 15px;
    border-radius: 15px;
    border: 1px solid {border_color};
}}

.stButton > button {{
    background: linear-gradient(90deg,#4f46e5,#9333ea);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    padding: 10px 20px;
}}

.stButton > button:hover {{
    background: linear-gradient(90deg,#7c3aed,#db2777);
    color: white;
}}

.section-heading {{
    color: #a78bfa;
    font-size: 25px;
    font-weight: 750;
    margin-top: 15px;
    margin-bottom: 15px;
}}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 5. FULL PROJECT HEADING
# ==================================================

st.markdown(
    """
    <div class="main-heading">
        📷 EDGE AI CAMERA FOR REAL-TIME PERSON AND PET DETECTION
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="sub-heading">
        Using Raspberry Pi with Weather Detection
    </div>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 6. LOAD AI MODELS
# ==================================================

@st.cache_resource
def load_models():
    return ObjectDetector(), WeatherClassifier()


try:

    detector, weather = load_models()

except Exception as e:

    st.error(f"Model loading failed: {e}")
    st.info("Please check your model files.")
    st.stop()


# ==================================================
# 7. HELPER FUNCTIONS
# ==================================================

def get_media_files():

    files = []

    if DATASET_DIR.exists():

        for path in DATASET_DIR.rglob("*"):

            if (
                path.is_file()
                and path.suffix.lower() in (
                    IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
                )
            ):

                files.append(path)

    return sorted(files)


def get_category(path):

    parts = [p.lower() for p in path.parts]

    if "weather" in parts:
        return "Weather"

    if "person" in parts:
        return "Person"

    if "cats_dogs" in parts:
        return "Cats and Dogs"

    return "Other"


def get_file_date(path):

    return datetime.fromtimestamp(
        path.stat().st_mtime
    ).date()


def run_detection(image, confidence, run_weather=True):

    bgr = cv2.cvtColor(
        np.array(image.convert("RGB")),
        cv2.COLOR_RGB2BGR
    )

    annotated, detections = detector.detect(
        bgr,
        confidence
    )

    label = None
    score = 0.0

    if run_weather and weather.is_ready:

        label, score = weather.predict(image)

    return annotated, detections, label, score


def display_results(image, confidence, run_weather=True):

    try:

        with st.spinner("AI is analysing the image..."):

            annotated, detections, label, score = run_detection(
                image,
                confidence,
                run_weather
            )

        st.subheader("🎯 Detection Output")

        st.image(
            cv2.cvtColor(
                annotated,
                cv2.COLOR_BGR2RGB
            ),
            use_container_width=True
        )

        st.subheader("🐾 Detected Objects")

        if detections:

            st.dataframe(
                detections,
                use_container_width=True
            )

        else:

            st.info("No target objects detected.")

        st.subheader("🌤️ Weather Classification")

        if not run_weather:

            st.info("Weather classification was not selected.")

        elif not weather.is_ready:

            st.warning("Weather model is not ready.")

        elif label is not None:

            st.success(
                f"{label.title()} — {score:.2f}% confidence"
            )

        else:

            st.warning("Weather prediction unavailable.")

        save_result(
            detections,
            label or "Not classified",
            score
        )

        st.success("Result saved successfully!")

    except Exception as e:

        st.error(f"Detection error: {e}")


# ==================================================
# 8. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.markdown("""
    <div class="welcome-card">
        <h1>Welcome to Edge AI Camera 👋</h1>
        <p>
            Real-time person and pet detection with
            intelligent weather classification.
        </p>
        <p>
            Designed for Raspberry Pi-based visual monitoring.
            Upload images, capture camera snapshots,
            explore datasets and search media by date.
        </p>
    </div>
    """, unsafe_allow_html=True)

    files = get_media_files()

    images = [
        f for f in files
        if f.suffix.lower() in IMAGE_EXTENSIONS
    ]

    videos = [
        f for f in files
        if f.suffix.lower() in VIDEO_EXTENSIONS
    ]

    st.markdown(
        '<div class="section-heading">📊 Dataset Overview</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown(f"""
        <div class="metric-card"
        style="background:#dbeafe;">
            <h3 style="color:#1d4ed8;">🖼️ Images</h3>
            <h1 style="color:#1e40af;">{len(images):,}</h1>
            <p style="color:#1e40af;">Available image files</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:

        st.markdown(f"""
        <div class="metric-card"
        style="background:#fce7f3;">
            <h3 style="color:#be185d;">🎬 Videos</h3>
            <h1 style="color:#9d174d;">{len(videos):,}</h1>
            <p style="color:#9d174d;">Available video files</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:

        st.markdown(f"""
        <div class="metric-card"
        style="background:#dcfce7;">
            <h3 style="color:#15803d;">📁 Total Media</h3>
            <h1 style="color:#166534;">{len(files):,}</h1>
            <p style="color:#166534;">Dataset files</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.markdown(
        '<div class="section-heading">✨ System Features</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:

        st.markdown("""
        <div class="feature-card">
            <h3>🎯 Person and Pet Detection</h3>
            <p>
                Detects people, cats and dogs from
                uploaded images and camera snapshots.
            </p>
        </div>

        <div class="feature-card">
            <h3>📸 Camera Monitoring</h3>
            <p>
                Captures images using a connected camera
                for AI-based analysis.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with right:

        st.markdown("""
        <div class="feature-card">
            <h3>🌦️ Weather Recognition</h3>
            <p>
                Recognises Cloudy, Rain, Shine and Sunrise.
            </p>
        </div>

        <div class="feature-card">
            <h3>📅 Date-Based Media Search</h3>
            <p>
                Finds images and videos using
                their file modification dates.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.markdown(
        '<div class="section-heading">📂 Dataset Distribution</div>',
        unsafe_allow_html=True
    )

    categories = [
        "Cats and Dogs",
        "Person",
        "Weather",
        "Other"
    ]

    category_counts = {
        category: sum(
            1 for f in images
            if get_category(f) == category
        )
        for category in categories
    }

    st.bar_chart(category_counts)

    st.divider()

    st.markdown("""
    <div class="welcome-card" style="text-align:center;">
        <h2>🚀 Intelligent Visual Monitoring</h2>
        <p>Detect • Analyse • Classify • Explore</p>
        <p>Smart technology for visual understanding.</p>
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# 9. IMAGE DETECTION
# ==================================================

elif page == "Image Detection":

    st.header("🖼️ Image Detection")

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "bmp", "webp"]
    )

    if uploaded:

        image = Image.open(uploaded).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        confidence = st.slider(
            "Detection Confidence",
            0.10, 0.90, 0.35, 0.05
        )

        run_weather = st.checkbox(
            "Enable Weather Classification",
            value=True
        )

        if st.button(
            "🚀 Run AI Detection",
            type="primary"
        ):

            display_results(
                image,
                confidence,
                run_weather
            )


# ==================================================
# 10. CAMERA CAPTURE
# ==================================================

elif page == "Camera Capture":

    st.header("📸 Camera Capture")

    st.write(
        "Capture an image using your connected camera."
    )

    camera_file = st.camera_input("Take a snapshot")

    if camera_file:

        image = Image.open(camera_file).convert("RGB")

        st.image(
            image,
            caption="Captured Image",
            use_container_width=True
        )

        confidence = st.slider(
            "Detection Confidence",
            0.10, 0.90, 0.35, 0.05,
            key="camera_confidence"
        )

        run_weather = st.checkbox(
            "Enable Weather Classification",
            value=True,
            key="camera_weather"
        )

        if st.button(
            "Analyse Camera Image",
            type="primary"
        ):

            display_results(
                image,
                confidence,
                run_weather
            )


# ==================================================
# 11. DATASET EXPLORER
# ==================================================

elif page == "Dataset Explorer":

    st.header("📂 Dataset Explorer")

    files = get_media_files()

    categories = [
        "All",
        "Cats and Dogs",
        "Person",
        "Weather",
        "Other"
    ]

    selected = st.selectbox(
        "Select Dataset Category",
        categories
    )

    if selected == "All":

        filtered = files

    else:

        filtered = [
            f for f in files
            if get_category(f) == selected
        ]

    st.write(f"Available files: {len(filtered)}")

    if filtered:

        selected_file = st.selectbox(
            "Choose an image or video",
            filtered,
            format_func=lambda x: str(
                x.relative_to(DATASET_DIR)
            )
        )

        if selected_file.suffix.lower() in IMAGE_EXTENSIONS:

            image = Image.open(
                selected_file
            ).convert("RGB")

            st.image(
                image,
                caption=selected_file.name,
                use_container_width=True
            )

            confidence = st.slider(
                "Detection Confidence",
                0.10, 0.90, 0.35, 0.05,
                key="explorer_confidence"
            )

            is_weather = (
                get_category(selected_file) == "Weather"
            )

            run_weather = st.checkbox(
                "Run Weather Classification",
                value=is_weather,
                key="explorer_weather"
            )

            if not is_weather and run_weather:

                st.warning(
                    "Weather predictions on person or pet images "
                    "may not be meaningful."
                )

            if st.button(
                "Run Dataset Detection",
                type="primary"
            ):

                display_results(
                    image,
                    confidence,
                    run_weather
                )

        else:

            st.video(str(selected_file))

            st.info(
                "Video playback is available. "
                "Frame-by-frame AI detection is not implemented yet."
            )

    else:

        st.warning("No media files found.")


# ==================================================
# 12. SEARCH BY DATE
# ==================================================

elif page == "Search by Date":

    st.header("📅 Search Images and Videos by Date")

    st.write(
        "Choose a date to find matching media "
        "inside your datasets folder."
    )

    st.info(
        "Search currently uses the file's last-modified date. "
        "This may differ from the original camera capture date."
    )

    selected_date = st.date_input(
        "Select Date",
        value=date.today(),
        max_value=date.today()
    )

    if st.button(
        "🔍 Search Media",
        type="primary"
    ):

        all_files = get_media_files()

        matching_files = []

        for file in all_files:

            try:

                if get_file_date(file) == selected_date:

                    matching_files.append(file)

            except OSError:

                continue

        st.divider()

        if matching_files:

            st.success(
                f"Found {len(matching_files)} matching file(s)."
            )

            for index, file in enumerate(matching_files):

                st.markdown(f"### 📁 {file.name}")

                st.caption(
                    f"Category: {get_category(file)} | "
                    f"Modified date: {get_file_date(file)}"
                )

                if file.suffix.lower() in IMAGE_EXTENSIONS:

                    image = Image.open(file).convert("RGB")

                    st.image(
                        image,
                        caption=file.name,
                        use_container_width=True
                    )

                    if st.button(
                        "Run AI Detection",
                        key=f"date_detect_{index}"
                    ):

                        display_results(
                            image,
                            0.35,
                            get_category(file) == "Weather"
                        )

                elif file.suffix.lower() in VIDEO_EXTENSIONS:

                    st.video(str(file))

                st.divider()

        else:

            st.warning(
                "No images or videos found for this date. "
                "Try another date."
            )


# ==================================================
# 13. DETECTION HISTORY
# ==================================================

elif page == "History":

    st.header("📜 Detection History")

    try:

        rows = get_history()

        if rows:

            history = []

            for r in rows:

                history.append({
                    "ID": r[0],
                    "Time": r[1],
                    "Detections": r[2],
                    "Weather": r[3],
                    "Confidence": r[4]
                })

            st.dataframe(
                history,
                use_container_width=True
            )

            st.metric(
                "Total Detection Records",
                len(rows)
            )

        else:

            st.info("No detection records available yet.")

    except Exception as e:

        st.error(f"History error: {e}")
