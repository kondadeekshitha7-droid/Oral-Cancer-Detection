import os
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Oral Cancer Screening",
    page_icon="🦷",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

.stApp {
    background-color: #f4f8fb;
    color: #263238;
}

.main-title {
    text-align: center;
    color: #087f8c;
    font-size: 38px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #526777;
    font-size: 17px;
}

/* Make alert text readable */
[data-testid="stAlert"] {
    color: #263238 !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #263238 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #252735;
}

[data-testid="stSidebar"] * {
    color: white;
}

/* Result metrics */
[data-testid="stMetricValue"] {
    color: #087f8c !important;
    font-weight: bold;
}

/* Buttons */
.stButton button {
    border-radius: 8px;
    font-weight: bold;
}

/* Footer */
.footer {
    text-align: center;
    color: gray;
    font-size: 13px;
}

</style>
""",unsafe_allow_html=True)
# ---------------- PROJECT DIRECTORY ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "EfficientNet_B0_Oral_Cancer.pth"
)

# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_model():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            "Trained model file is missing."
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model = models.efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        2
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    return model, device


# ---------------- IMAGE TRANSFORMATION ----------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("🦷 Oral Screening")

    st.write("AI-powered oral image classification")

    st.divider()

    st.subheader("How to use")

    st.write("""
    1. Select an oral image.
    2. Preview the uploaded image.
    3. Click Analyse Image.
    4. View the classification result.
    """)

    st.divider()

    st.subheader("Model Information")

    st.write("Architecture: EfficientNet-B0")
    st.write("Framework: PyTorch")
    st.write("Classes: Cancer / Non-Cancer")
    st.write("Input size: 224 × 224")

    st.divider()

    st.caption(
        "Academic research prototype. "
        "Not intended for medical diagnosis."
    )


# ---------------- MAIN HEADER ----------------

st.markdown(
    '<div class="main-title">🦷 Oral Cancer Detection System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Based Oral Image Screening</div>',
    unsafe_allow_html=True
)

st.write("")

st.info(
    "Upload an oral image to obtain an experimental "
    "Cancer / Non-Cancer classification."
)

# ---------------- IMAGE UPLOAD ----------------

st.subheader("📤 Upload Oral Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG and PNG"
)

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns([1, 1])

        with left:

            st.subheader("Uploaded Image")

            st.image(
                image,
                use_container_width=True
            )

            st.caption(
                f"Image dimensions: {image.width} × {image.height}"
            )

        with right:

            st.subheader("Image Analysis")

            st.write(
                "Your image is ready for classification."
            )

            predict_button = st.button(
                "🔍 Analyse Image",
                type="primary",
                use_container_width=True
            )

            if predict_button:

                try:

                    with st.spinner("Analysing image..."):

                        model, device = load_model()

                        image_tensor = transform(
                            image
                        ).unsqueeze(0).to(device)

                        with torch.no_grad():

                            outputs = model(image_tensor)

                            probabilities = torch.softmax(
                                outputs,
                                dim=1
                            )[0]

                        classes = [
                            "Cancer",
                            "Non-Cancer"
                        ]

                        predicted_index = (
                            probabilities.argmax().item()
                        )

                        prediction = classes[predicted_index]

                        confidence = (
                            probabilities[predicted_index].item()
                            * 100
                        )

                    st.divider()

                    st.subheader("📊 Prediction Result")

                    if prediction == "Cancer":

                        st.error(
                            "Cancer class predicted"
                        )

                        st.warning(
                            "Please seek evaluation by a "
                            "qualified healthcare professional."
                        )

                    else:

                        st.success(
                            "Non-Cancer class predicted"
                        )

                        st.info(
                            "This result does not rule out "
                            "oral cancer or other disease."
                        )

                    st.metric(
                        "Model Confidence",
                        f"{confidence:.2f}%"
                    )

                    st.write("### Class Probabilities")

                    cancer_score = (
                        probabilities[0].item()
                    )

                    non_cancer_score = (
                        probabilities[1].item()
                    )

                    st.write("Cancer")

                    st.progress(cancer_score)

                    st.write(
                        f"{cancer_score * 100:.2f}%"
                    )

                    st.write("Non-Cancer")

                    st.progress(non_cancer_score)

                    st.write(
                        f"{non_cancer_score * 100:.2f}%"
                    )

                    st.divider()

                    st.warning(
                        "MEDICAL DISCLAIMER: This application "
                        "is an experimental research prototype. "
                        "It is not clinically validated and "
                        "cannot diagnose or rule out cancer. "
                        "Consult a qualified healthcare professional "
                        "for proper examination."
                    )

                except Exception as e:

                    st.error(
                        f"Prediction error: {str(e)}"
                    )

    except Exception as e:

        st.error(
            f"Image processing error: {str(e)}"
        )


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    '<div class="footer">'
    'EfficientNet-B0 | PyTorch | Streamlit'
    '<br>Developed for Academic Research Purposes'
    '</div>',
    unsafe_allow_html=True
)