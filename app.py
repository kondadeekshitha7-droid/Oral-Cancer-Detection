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

/* FILE UPLOADER */
[data-testid="stFileUploader"] {
    background-color: #FFFFFF !important;
    border-radius: 12px !important;
    padding: 15px !important;
}

/* UPLOAD AREA */
[data-testid="stFileUploaderDropzone"] {
    background-color: #FFFFFF !important;
    border: 2px dashed #75B9C9 !important;
    border-radius: 12px !important;
}

/* UPLOAD BUTTON */
[data-testid="stFileUploaderDropzone"] button {
    background-color: #087E8B !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
}

/* BUTTON TEXT */
[data-testid="stFileUploaderDropzone"] button * {
    color: #FFFFFF !important;
}

/* UPLOAD INSTRUCTIONS */
[data-testid="stFileUploaderDropzoneInstructions"] * {
    color: #244B60 !important;
}

/* FILE SIZE TEXT */
[data-testid="stFileUploader"] small {
    color: #456575 !important;
}

</style>
""", unsafe_allow_html=True)

# ---------------- PROJECT DIRECTORY ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "EfficientNet_B0_Oral_Cancer.pth"
)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError("Model file not found!")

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

    st.subheader("How to Use")

    st.write("""
    1. Upload an oral image.
    2. Preview the uploaded image.
    3. Click Analyse Image.
    4. View the classification result.
    """)

    st.divider()

    st.subheader("Model Information")

    st.write("Architecture: EfficientNet-B0")
    st.write("Framework: PyTorch")
    st.write("Classes: Cancer / Non-Cancer")
    st.write("Input Size: 224 × 224")

    st.divider()

    st.caption(
        "Academic research prototype. "
        "Not intended for medical diagnosis."
    )


# ---------------- MAIN HEADER ----------------

st.markdown(
    '<div class="main-title">'
    '🦷 Oral Cancer Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Based Oral Image Screening'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Upload an oral image to obtain an experimental "
    "Cancer / Non-Cancer classification."
)


# ---------------- IMAGE UPLOAD ----------------

st.subheader("📤 Upload Oral Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns(2)

        # IMAGE PREVIEW

        with left:

            st.subheader("Uploaded Image")

            st.image(
                image,
                use_container_width=True
            )

            st.caption(
                f"Image dimensions: "
                f"{image.width} × {image.height}"
            )

        # IMAGE ANALYSIS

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

        # ---------------- PREDICTION ----------------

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

                    # Confirm this order against
                    # your original training code.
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

                # ---------------- RESULT ----------------

                st.divider()

                st.markdown(
                    '<div class="result-heading">'
                    '📊 Prediction Result'
                    '</div>',
                    unsafe_allow_html=True
                )

                if prediction == "Cancer":

                    st.error("Cancer class predicted")

                    st.warning(
                        "Please seek evaluation by a "
                        "qualified healthcare professional."
                    )

                else:

                    st.success("Non-Cancer class predicted")

                    st.info(
                        "This result does not rule out "
                        "oral cancer or other disease."
                    )

                # ---------------- CONFIDENCE ----------------

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

                # ---------------- PROBABILITIES ----------------

                st.subheader("Class Probabilities")

                cancer_score = probabilities[0].item()
                non_cancer_score = probabilities[1].item()

                st.write("Cancer")
                st.progress(cancer_score)
                st.write(f"{cancer_score * 100:.2f}%")

                st.write("Non-Cancer")
                st.progress(non_cancer_score)
                st.write(f"{non_cancer_score * 100:.2f}%")

                # ---------------- DISCLAIMER ----------------

                st.divider()

                st.warning(
                    "MEDICAL DISCLAIMER: This application "
                    "is an experimental academic research "
                    "prototype. It is not clinically validated "
                    "and cannot diagnose or rule out cancer. "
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
