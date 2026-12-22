import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Super Resolution Image Processing Studio",
    page_icon="🖼️",
    layout="wide"
)

st.markdown("""
<style>
/* Main dashboard background */
.stApp {
    background: linear-gradient(135deg, #0b1220, #14243b, #102b46);
    color: #f1f5f9;
}

/* Main headings */
h1, h2, h3 {
    color: #e2f3ff !important;
    font-weight: 700;
}

/* Paragraphs and labels */
p, label, .stMarkdown {
    color: #d4e2f0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #091525;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #1b3049;
    border: 1px solid #31516f;
    padding: 18px;
    border-radius: 12px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #0878d1, #06a6c7);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #0795df;
    color: white;
    border: none;
}

/* Download button */
.stDownloadButton > button {
    background: #0878d1;
    color: white;
    border-radius: 9px;
    border: none;
}

/* Section separators */
hr {
    border-color: #31516f;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #31516f;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)
st.sidebar.title("🖼️ Navigation")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Go to",
    [
        "Project Overview",
        "Image Upload",
        "Image Preprocessing",
        "Super Resolution",
        "Quality Evaluation",
        "Dataset Analysis",
        "Intelligent Analytics",
        "Download Results"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Super Resolution Image Processing Studio")
st.sidebar.caption("MSc Data Science Mini Project")
st.sidebar.markdown("---")

st.sidebar.markdown("### 📌 Project Details")
st.sidebar.write("**Project:** Super Resolution")
st.sidebar.write("**Dataset:** DIV2K")
st.sidebar.write("**Methods:** Bicubic, Lanczos, EDSR")
st.sidebar.write("**Scale Factor:** 4×")

st.sidebar.markdown("---")
st.sidebar.success("System Ready")
# Dashboard title
st.title("🖼️ Super Resolution Image Processing Studio")

st.markdown("""
### AI-Based Intelligent Image Processing and Analysis System

This project performs image preprocessing, frequency analysis,
segmentation, feature extraction and super-resolution comparison.
""")

st.divider()

st.header("📊 Project Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Training Images", "800")
col2.metric("Validation Images", "100")
col3.metric("Total Images", "900")

st.success("Dataset analysis and image processing stages completed!")

st.info("Welcome to the Super Resolution Image Processing Dashboard.")
st.divider()

st.header("📤 Upload an Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    from PIL import Image

    image = Image.open(uploaded_file)

    st.subheader("Uploaded Image")
    st.image(image, caption="Original Image", use_container_width=True)

    st.write("Image dimensions:", image.size)
    st.write("Image format:", image.format)
    st.divider()

st.header("🛠️ Image Preprocessing")

if uploaded_file is not None:

    import cv2
    import numpy as np

    image_array = np.array(image)
    image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Grayscale Image")
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        st.image(gray, caption="Grayscale", clamp=True)

    with col2:
        st.subheader("Resized Image")
        resized = cv2.resize(image_bgr, (512, 512))
        resized_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        st.image(resized_rgb, caption="512 × 512", channels="RGB")

    st.success("Image preprocessing completed!")
    st.divider()

st.header("🚀 Super Resolution")

if uploaded_file is not None:

    st.write("Choose a super-resolution method:")

    method = st.selectbox(
        "Select Method",
        ["Bicubic", "Lanczos", "EDSR"]
    )

    if st.button("Run Super Resolution"):

        import time
        import cv2
        import numpy as np

        original = np.array(image.convert("RGB"))
        height, width = original.shape[:2]

        # Create low-resolution image
        low_resolution = cv2.resize(
            original,
            (width // 4, height // 4),
            interpolation=cv2.INTER_AREA
        )

        if method == "Bicubic":
            start = time.time()
            result = cv2.resize(
                low_resolution,
                (width, height),
                interpolation=cv2.INTER_CUBIC
            )

        elif method == "Lanczos":
            start = time.time()
            result = cv2.resize(
                low_resolution,
                (width, height),
                interpolation=cv2.INTER_LANCZOS4
            )

        else:
            start = time.time()

            model = cv2.dnn_superres.DnnSuperResImpl_create()

            model_path = Path(__file__).parent / "models" / "EDSR_x4.pb"

            model.readModel(str(model_path))
            model.setModel("edsr", 4)

            result = model.upsample(
                cv2.cvtColor(low_resolution, cv2.COLOR_RGB2BGR)
            )

            result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

        processing_time = time.time() - start

        st.subheader(f"{method} Result")

        col1, col2 = st.columns(2)

        with col1:
            st.image(low_resolution, caption="Low Resolution")

        with col2:
            st.image(result, caption=f"{method} Super Resolution")

        st.metric("Processing Time", f"{processing_time:.2f} seconds")

        st.success(f"{method} processing completed!")
        st.divider()

st.header("📈 Image Quality Evaluation")

if uploaded_file is not None:

    import cv2
    import numpy as np
    import time
    from skimage.metrics import (
        peak_signal_noise_ratio,
        structural_similarity,
        mean_squared_error
    )

    if st.button("Calculate Quality Metrics"):

        original = np.array(image.convert("RGB"))
        height, width = original.shape[:2]

        low_resolution = cv2.resize(
            original,
            (width // 4, height // 4),
            interpolation=cv2.INTER_AREA
        )

        results = []

        # Bicubic
        start = time.time()
        bicubic = cv2.resize(
            low_resolution,
            (width, height),
            interpolation=cv2.INTER_CUBIC
        )
        bicubic_time = time.time() - start

        # Lanczos
        start = time.time()
        lanczos = cv2.resize(
            low_resolution,
            (width, height),
            interpolation=cv2.INTER_LANCZOS4
        )
        lanczos_time = time.time() - start

        # EDSR
        with st.spinner("Running EDSR model..."):
            start = time.time()

            model = cv2.dnn_superres.DnnSuperResImpl_create()
            model_path = Path(__file__).parent / "models" / "EDSR_x4.pb"
            model.readModel(str(model_path))
            model.setModel("edsr", 4)

            edsr = model.upsample(
                cv2.cvtColor(low_resolution, cv2.COLOR_RGB2BGR)
            )
            edsr = cv2.cvtColor(edsr, cv2.COLOR_BGR2RGB)

            edsr_time = time.time() - start

        methods = {
            "Bicubic": (bicubic, bicubic_time),
            "Lanczos": (lanczos, lanczos_time),
            "EDSR": (edsr, edsr_time)
        }

        for name, (output, processing_time) in methods.items():

            psnr = peak_signal_noise_ratio(original, output)
            ssim = structural_similarity(
                original,
                output,
                channel_axis=2,
                data_range=255
            )
            mse = mean_squared_error(original, output)

            results.append({
                "Method": name,
                "PSNR": round(psnr, 4),
                "SSIM": round(ssim, 4),
                "MSE": round(mse, 4),
                "Time (seconds)": round(processing_time, 2)
            })

        metrics_df = pd.DataFrame(results)

        st.dataframe(metrics_df, use_container_width=True)

        st.success("All three methods evaluated successfully!")
        st.divider()

st.header("📊 Performance Comparison Charts")

if "metrics_df" in locals():

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("PSNR Comparison")
        st.bar_chart(
            metrics_df.set_index("Method")["PSNR"]
        )

        st.subheader("SSIM Comparison")
        st.bar_chart(
            metrics_df.set_index("Method")["SSIM"]
        )

    with chart_col2:
        st.subheader("MSE Comparison")
        st.bar_chart(
            metrics_df.set_index("Method")["MSE"]
        )

        st.subheader("Processing Time")
        st.bar_chart(
            metrics_df.set_index("Method")["Time (seconds)"]
        )
        st.divider()

st.header("📁 Dataset Analysis")

st.write("DIV2K Image Dataset Summary")

col1, col2, col3 = st.columns(3)

col1.metric("Training Images", 800)
col2.metric("Validation Images", 100)
col3.metric("Total Images", 900)

st.subheader("Image Quality Analysis")

output_folder = Path(__file__).parent / "outputs"

if (output_folder / "resolution_distribution.png").exists():
    st.image(
        str(output_folder / "resolution_distribution.png"),
        caption="Resolution Distribution"
    )

if (output_folder / "brightness_distribution.png").exists():
    st.image(
        str(output_folder / "brightness_distribution.png"),
        caption="Brightness Distribution"
    )

if (output_folder / "contrast_distribution.png").exists():
    st.image(
        str(output_folder / "contrast_distribution.png"),
        caption="Contrast Distribution"
    )

st.success("Dataset analysis displayed successfully!")
st.divider()

st.header("🧠 Intelligent Analytics")

output_folder = Path(__file__).parent / "outputs"

st.subheader("Shape Feature Analysis")

shape_file = output_folder / "shape_features.csv"

if shape_file.exists():
    shape_df = pd.read_csv(shape_file)
    st.dataframe(shape_df.head(10), use_container_width=True)
    st.metric("Detected Contours", len(shape_df))

st.subheader("Texture Feature Analysis")

texture_file = output_folder / "texture_features.csv"

if texture_file.exists():
    texture_df = pd.read_csv(texture_file)
    st.dataframe(texture_df, use_container_width=True)

st.subheader("Colour Feature Analysis")

colour_file = output_folder / "colour_features.csv"

if colour_file.exists():
    colour_df = pd.read_csv(colour_file)
    st.dataframe(colour_df, use_container_width=True)

    if (output_folder / "rgb_colour_histogram.png").exists():
        st.image(
            str(output_folder / "rgb_colour_histogram.png"),
            caption="RGB Colour Distribution"
        )

st.success("Feature analysis displayed successfully!")
st.divider()

st.header("📥 Download Project Results")

st.write("Download your image quality evaluation report.")

if "metrics_df" in locals():

    csv_data = metrics_df.to_csv(index=False)

    st.download_button(
        label="⬇️ Download Metrics Report",
        data=csv_data,
        file_name="super_resolution_metrics.csv",
        mime="text/csv"
    )

else:
    st.info("Calculate image quality metrics first to enable the download.")