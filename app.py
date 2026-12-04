
import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image, ImageOps


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DigitAI | Handwritten Recognition",
    page_icon="✍️",
    layout="wide"
)

if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

if "history" not in st.session_state:
    st.session_state.history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# CPU only
tf.config.set_visible_devices([], "GPU")


# ==========================================
# 2. CUSTOM DESIGN
# ==========================================
st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #f8f7ff 0%,
        #fffaf5 50%,
        #f4f9ff 100%
    );
    color: #292b3a;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1 {
    color: #292b45 !important;
    font-weight: 800 !important;
    letter-spacing: -1.5px;
}

h2, h3 {
    color: #343650 !important;
}

.st-key-draw_panel {
    background: linear-gradient(145deg, #f0edff, #f8f5ff);
    border: 1px solid #e0d9ff;
    border-radius: 25px;
    padding: 25px;
    box-shadow: 0 8px 25px rgba(92, 74, 160, 0.07);
}

.st-key-result_panel {
    background: linear-gradient(145deg, #fff1e8, #fff9f2);
    border: 1px solid #f6ddcb;
    border-radius: 25px;
    padding: 25px;
    box-shadow: 0 8px 25px rgba(180, 112, 65, 0.07);
}

.stButton > button {
    border-radius: 50px !important;
    min-height: 48px;
    font-weight: 700 !important;
    border: none !important;
    transition: all 0.2s ease;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #7565d9, #9282ed) !important;
    color: white !important;
}

.stButton > button[kind="secondary"] {
    background: white !important;
    color: #6557a8 !important;
    border: 1px solid #d9d1f5 !important;
}

.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #8373df, #b39cf4);
    border-radius: 20px;
}

.stProgress > div > div {
    background-color: #e9e4f3;
    border-radius: 20px;
}

[data-testid="stMetric"] {
    background: rgba(255,255,255,0.7);
    padding: 15px;
    border-radius: 16px;
    border: 1px solid #e8dfeb;
}

[data-testid="stAlert"] {
    border-radius: 15px;
}

.eyebrow {
    color: #8172c7;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
}

.footer {
    text-align: center;
    color: #9290a3;
    font-size: 13px;
    padding-top: 20px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("mnist_cnn.keras")


model = load_model()


# ==========================================
# 4. IMPROVED IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image_data):

    # Convert RGBA canvas image into grayscale
    image = Image.fromarray(
        image_data.astype("uint8")
    ).convert("L")

    # White background becomes black
    # Black drawing becomes white
    image = ImageOps.invert(image)

    # Remove faint pixels
    mask = image.point(
        lambda p: 255 if p > 40 else 0
    )

    # Find digit boundaries
    bbox = mask.getbbox()

    if bbox is None:
        return None

    # Crop around digit
    image = image.crop(bbox)

    # Resize while preserving aspect ratio
    image.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    # Place digit on a 28x28 black canvas
    final_image = Image.new("L", (28, 28), 0)

    x = (28 - image.width) // 2
    y = (28 - image.height) // 2

    final_image.paste(image, (x, y))

    # --------------------------------------
    # CENTER OF MASS ALIGNMENT
    # --------------------------------------

    pixels = np.array(
        final_image,
        dtype="float32"
    )

    total_mass = pixels.sum()

    if total_mass > 0:

        rows, cols = np.indices(pixels.shape)

        center_x = (cols * pixels).sum() / total_mass
        center_y = (rows * pixels).sum() / total_mass

        # MNIST image center
        target_x = 13.5
        target_y = 13.5

        shift_x = int(round(target_x - center_x))
        shift_y = int(round(target_y - center_y))

        # Translate image without changing its dimensions
        final_image = final_image.transform(
            (28, 28),
            Image.Transform.AFFINE,
            (1, 0, -shift_x, 0, 1, -shift_y),
            resample=Image.Resampling.BICUBIC
        )

    # Normalize pixels between 0 and 1
    image_array = np.array(
        final_image,
        dtype="float32"
    ) / 255.0

    # CNN expects shape (1, 28, 28, 1)
    return image_array.reshape(1, 28, 28, 1)


# ==========================================
# 5. PREDICTION FUNCTION
# ==========================================

def predict_digit(processed_image):

    predictions = model.predict(
        processed_image,
        verbose=0
    )[0]

    predicted_digit = int(np.argmax(predictions))

    confidence = float(
        predictions[predicted_digit] * 100
    )

    # Get indices of three highest probabilities
    top_indices = np.argsort(predictions)[-3:][::-1]

    top_predictions = [
        {
            "digit": int(index),
            "probability": float(predictions[index])
        }
        for index in top_indices
    ]

    return {
        "digit": predicted_digit,
        "confidence": confidence,
        "top_predictions": top_predictions,
        "all_predictions": predictions.tolist(),
        "processed_image": processed_image[0, :, :, 0]
    }


# ==========================================
# 6. HEADER
# ==========================================


st.title("Let's recognize some digits.")

st.write(
    "Draw a digit below and let the AI take its guess."
)


# ==========================================
# 7. MAIN LAYOUT
# ==========================================

left, right = st.columns([1.05, 1], gap="large")


# ==========================================
# 8. DRAWING PANEL
# ==========================================

with left:

    with st.container(border=True, key="draw_panel"):

        st.markdown("### Canvas")

        st.caption(
            "Draw a digit in the box below."
        )

        from streamlit_drawable_canvas import st_canvas

        canvas_result = st_canvas(
            fill_color="rgba(255, 255, 255, 0)",
            stroke_width=18,
            stroke_color="#000000",
            background_color="#FFFFFF",
            width=420,
            height=420,
            drawing_mode="freedraw",
            key=f"digit_canvas_{st.session_state.canvas_key}",
            return_image_data=True
        )

        st.caption(
            " Tip: Draw one large digit in the centre."
        )

        predict_button = st.button(
            " Recognize digit",
            type="primary",
            use_container_width=True
        )

        clear_button = st.button(
            "↻ Start over",
            type="secondary",
            use_container_width=True
        )

        if clear_button:
            st.session_state.canvas_key += 1
            st.session_state.last_prediction = None
            st.rerun()


# ==========================================
# 9. RUN PREDICTION
# ==========================================

if predict_button:

    if canvas_result.image_data is None:

        st.warning("Please draw a digit first.")

    else:

        processed_image = preprocess_image(
            canvas_result.image_data
        )

        if processed_image is None:

            st.warning("The canvas is empty. Draw a digit first.")

        else:

            result = predict_digit(processed_image)

            st.session_state.last_prediction = result

            # Save prediction history
            st.session_state.history.insert(
                0,
                {
                    "digit": result["digit"],
                    "confidence": result["confidence"],
                    "top_predictions": result["top_predictions"]
                }
            )

            # Keep only the latest 10 predictions
            st.session_state.history = (
                st.session_state.history[:10]
            )


# ==========================================
# 10. PREDICTION RESULT PANEL
# ==========================================

with right:

    with st.container(border=True, key="result_panel"):

        st.markdown("### AI's guess")

        st.caption("Here's what the model thinks.")

        result = st.session_state.last_prediction

        if result is not None:

            digit = result["digit"]
            confidence = result["confidence"]

            if confidence >= 85:
                confidence_label = "High confidence"
                confidence_color = "#25865b"

            elif confidence >= 60:
                confidence_label = "Moderate confidence"
                confidence_color = "#b47b24"

            else:
                confidence_label = "Low confidence"
                confidence_color = "#c14f55"

            st.markdown(
                f"""
                <div style="
                    background: linear-gradient(135deg, #ffffff, #fff8f2);
                    border-radius: 22px;
                    padding: 22px;
                    text-align: center;
                    border: 1px solid #f3dfd0;
                    margin: 10px 0 20px 0;
                ">
                    <div style="
                        color: #9a887d;
                        font-size: 14px;
                        font-weight: 600;
                    ">
                        I THINK YOU DREW
                    </div>
                        {digit}
                </div>
                """,
                unsafe_allow_html=True
            )

            st.metric(
                "Prediction confidence",
                f"{confidence:.2f}%"
            )

            st.markdown("#### Top 3 predictions")

            for item in result["top_predictions"]:

                col1, col2, col3 = st.columns([1, 4, 1])

                with col1:
                    st.markdown(
                        f"**{item['digit']}**"
                    )

                with col2:
                    st.progress(
                        item["probability"]
                    )

                with col3:
                    st.caption(
                        f"{item['probability'] * 100:.1f}%"
                    )

            with st.expander("See all 10 probabilities"):

                for index, probability in enumerate(
                    result["all_predictions"]
                ):

                    col1, col2 = st.columns([1, 5])

                    with col1:
                        st.write(f"**{index}**")

                    with col2:
                        st.progress(float(probability))

            with st.expander("See what the model sees"):

                st.caption(
                    "Processed input image (28 × 28 pixels)"
                )

                st.image(
                    result["processed_image"],
                    width=220,
                    clamp=True
                )

        else:

            st.info(
                "Your prediction will appear here after "
                "you draw a digit and click Recognize."
            )


# ==========================================
# 11. PREDICTION HISTORY
# ==========================================

st.write("")
st.divider()

st.markdown("### Prediction history")

st.caption(
    "Your latest 10 predictions in this session."
)

if st.session_state.history:

    history_columns = st.columns(5)

    for index, item in enumerate(
        st.session_state.history[:5]
    ):

        with history_columns[index]:

            st.markdown(
                f"""
                <div style="
                    background: white;
                    border: 1px solid #e5def5;
                    border-radius: 16px;
                    padding: 14px;
                    text-align: center;
                    margin-bottom: 12px;
                ">
                        {item['digit']} 
                        <br>
                        {item['confidence']:.1f}% confidence
                </div>
                """,
                unsafe_allow_html=True
            )

    if len(st.session_state.history) > 5:

        history_columns = st.columns(5)

        for index, item in enumerate(
            st.session_state.history[5:10]
        ):

            with history_columns[index]:

                st.markdown(
                    f"""
                    <div style="
                        background: white;
                        border: 1px solid #e5def5;
                        border-radius: 16px;
                        padding: 14px;
                        text-align: center;
                        margin-bottom: 12px;
                    ">
                            {item['confidence']:.1f}% confidence
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    if st.button("Clear prediction history"):
        st.session_state.history = []
        st.rerun()

else:

    st.info(
        "No predictions yet. Your first drawing will appear here!"
    )


# ==========================================
# 12. FOOTER
# ==========================================

st.write("")
st.divider()

st.markdown(
    """
    <div class="footer">
        ✦ DigitAI | Python • TensorFlow • CNN • Streamlit
        <br><br>
        A tiny project exploring the magic of machine learning.
    </div>
    """,
    unsafe_allow_html=True
)
