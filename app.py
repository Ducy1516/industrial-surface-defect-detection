from pathlib import Path
from typing import Tuple

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
import segmentation_models_pytorch as smp


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CLASSIFICATION_MODEL_PATH = (
    BASE_DIR / "weights" / "model1_mobilenetv2_best.pth"
)

SEGMENTATION_MODEL_PATH = (
    BASE_DIR / "weights" / "model2_unet_resnet18_best.pth"
)

IMAGE_SIZE_CLS = 224
IMAGE_SIZE_SEG = 256

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Binary classification labels
# 0 = good
# 1 = defect
GOOD_LABEL = "good"
DEFECT_LABEL = "defect"


# ============================================================
# STREAMLIT PAGE
# ============================================================

st.set_page_config(
    page_title="Bottle Defect Inspection Demo",
    page_icon="🔍",
    layout="wide",
)

st.title("Bottle Surface Defect Inspection Demo")

st.caption(
    "Internship Thesis Demo System — Classification + Segmentation"
)


# ============================================================
# PREPROCESSING
# ============================================================

classification_transform = transforms.Compose(
    [
        transforms.Resize(
            (IMAGE_SIZE_CLS, IMAGE_SIZE_CLS)
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

# Match the validation/test preprocessing used for Model 2 in the thesis.
segmentation_transform = A.Compose(
    [
        A.Resize(IMAGE_SIZE_SEG, IMAGE_SIZE_SEG),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
        ToTensorV2(),
    ]
)


# ============================================================
# MODEL 1 — MOBILENETV2
# ============================================================

@st.cache_resource
def load_classification_model():

    model = models.mobilenet_v2(
        weights=None
    )

    # Binary output
    model.classifier[1] = nn.Linear(
        model.last_channel,
        1,
    )

    if not CLASSIFICATION_MODEL_PATH.exists():
        return (
            None,
            f"Model 1 not found: "
            f"{CLASSIFICATION_MODEL_PATH}",
        )

    checkpoint = torch.load(
        str(CLASSIFICATION_MODEL_PATH),
        map_location=DEVICE,
        weights_only=True,
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        checkpoint = checkpoint[
            "model_state_dict"
        ]

    model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    return model, None


# ============================================================
# MODEL 2 — U-NET + RESNET18
# ============================================================

@st.cache_resource
def load_segmentation_model():

    model = smp.Unet(
        encoder_name="resnet18",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )

    if not SEGMENTATION_MODEL_PATH.exists():
        return (
            None,
            f"Model 2 not found: "
            f"{SEGMENTATION_MODEL_PATH}",
        )

    checkpoint = torch.load(
        str(SEGMENTATION_MODEL_PATH),
        map_location=DEVICE,
        weights_only=True,
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        checkpoint = checkpoint[
            "model_state_dict"
        ]

    model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    return model, None


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def pil_to_rgb_array(
    image: Image.Image,
) -> np.ndarray:

    return np.array(
        image.convert("RGB")
    )


def predict_classification(
    image: Image.Image,
    model,
) -> Tuple[str, float, float]:

    image_tensor = (
        classification_transform(image)
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.no_grad():

        logit = model(image_tensor)

        # 1 = defect
        prob_defect = torch.sigmoid(
            logit
        ).item()

    if prob_defect >= 0.5:

        predicted_label = DEFECT_LABEL
        confidence = prob_defect

    else:

        predicted_label = GOOD_LABEL
        confidence = 1 - prob_defect

    return (
        predicted_label,
        confidence,
        prob_defect,
    )


def predict_segmentation(
    image: Image.Image,
    model,
    threshold: float,
):

    original = pil_to_rgb_array(
        image
    )

    original_height, original_width = (
        original.shape[:2]
    )

    image_tensor = (
        segmentation_transform(image=original)["image"]
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.no_grad():

        logits = model(
            image_tensor
        )

        probability_map = (
            torch.sigmoid(logits)[
                0, 0
            ]
            .cpu()
            .numpy()
        )

    binary_mask = (
        probability_map >= threshold
    ).astype(np.uint8)

    probability_map = cv2.resize(
        probability_map,
        (
            original_width,
            original_height,
        ),
        interpolation=cv2.INTER_LINEAR,
    )

    binary_mask = cv2.resize(
        binary_mask,
        (
            original_width,
            original_height,
        ),
        interpolation=cv2.INTER_NEAREST,
    )

    defect_ratio = float(
        binary_mask.mean()
    )

    return (
        probability_map,
        binary_mask,
        defect_ratio,
    )


def create_overlay(
    image_rgb: np.ndarray,
    mask: np.ndarray,
):

    overlay = image_rgb.copy()

    red_layer = np.zeros_like(
        overlay
    )

    red_layer[:, :, 0] = 255

    alpha = 0.35

    mask_3channel = np.stack(
        [mask] * 3,
        axis=-1,
    )

    overlay = np.where(
        mask_3channel > 0,
        (
            overlay * (1 - alpha)
            + red_layer * alpha
        ).astype(np.uint8),
        overlay,
    )

    return overlay


def make_heatmap(
    probability_map: np.ndarray,
):

    heatmap = (
        probability_map * 255
    ).astype(np.uint8)

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET,
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB,
    )

    return heatmap


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("Settings")

st.sidebar.write(
    f"Device: **{DEVICE}**"
)

st.sidebar.write(
    "Classification model:"
)

st.sidebar.code(
    str(
        CLASSIFICATION_MODEL_PATH
    )
)

st.sidebar.write(
    "Segmentation model:"
)

st.sidebar.code(
    str(
        SEGMENTATION_MODEL_PATH
    )
)

segmentation_threshold = (
    st.sidebar.slider(
        "Segmentation threshold",
        min_value=0.10,
        max_value=0.99,
        value=0.50,
        step=0.01,
    )
)


# ============================================================
# TABS
# ============================================================

overview_tab, model1_tab, model2_tab = (
    st.tabs(
        [
            "Overview",
            "Model 1 - Classification",
            "Model 2 - Segmentation",
        ]
    )
)


# ============================================================
# OVERVIEW
# ============================================================

with overview_tab:

    st.subheader(
        "System Overview"
    )

    st.markdown(
        """
This demo system demonstrates the
industrial bottle defect inspection
pipeline developed in this thesis.

**Pipeline**

1. Input bottle image
2. Image preprocessing
3. Model inference
4. Prediction and visualization

**Model 1:** MobileNetV2 binary
classification (*good* vs *defect*)

**Model 2:** U-Net with ResNet18
encoder for defect localization
"""
    )

    st.info(
        "The application is implemented "
        "as a local Streamlit prototype "
        "for thesis demonstration."
    )


# ============================================================
# MODEL 1 TAB
# ============================================================

with model1_tab:

    st.subheader(
        "Model 1 — Binary Classification"
    )

    classification_model, cls_error = (
        load_classification_model()
    )

    if cls_error:

        st.error(cls_error)

    else:

        uploaded_cls = (
            st.file_uploader(
                "Upload a bottle image",
                type=[
                    "png",
                    "jpg",
                    "jpeg",
                ],
                key="model1_uploader",
            )
        )

        if uploaded_cls is not None:

            input_image = Image.open(
                uploaded_cls
            ).convert("RGB")

            prediction, confidence, prob_defect = (
                predict_classification(
                    input_image,
                    classification_model,
                )
            )

            image_column, result_column = (
                st.columns(2)
            )

            with image_column:

                st.image(
                    input_image,
                    caption="Input Image",
                    width="stretch",
                )

            with result_column:

                st.subheader(
                    "Prediction Result"
                )

                if prediction == GOOD_LABEL:

                    st.success(
                        "Predicted class: "
                        "**good**"
                    )

                else:

                    st.warning(
                        "Predicted class: "
                        "**defect**"
                    )

                st.metric(
                    "Model confidence (uncalibrated)",
                    f"{confidence * 100:.2f}%",
                )

                st.write(
                    "Binary probabilities:"
                )

                st.json(
                    {
                        "good": (
                            f"{(1-prob_defect)*100:.2f}%"
                        ),
                        "defect": (
                            f"{prob_defect*100:.2f}%"
                        ),
                    }
                )


# ============================================================
# MODEL 2 TAB
# ============================================================

with model2_tab:

    st.subheader(
        "Model 2 — Defect Segmentation"
    )

    segmentation_model, seg_error = (
        load_segmentation_model()
    )

    if seg_error:

        st.error(seg_error)

    else:

        uploaded_seg = (
            st.file_uploader(
                "Upload a bottle image",
                type=[
                    "png",
                    "jpg",
                    "jpeg",
                ],
                key="model2_uploader",
            )
        )

        if uploaded_seg is not None:

            input_image = Image.open(
                uploaded_seg
            ).convert("RGB")

            image_rgb = (
                pil_to_rgb_array(
                    input_image
                )
            )

            (
                probability_map,
                mask,
                defect_ratio,
            ) = predict_segmentation(
                input_image,
                segmentation_model,
                segmentation_threshold,
            )

            overlay = create_overlay(
                image_rgb,
                mask,
            )

            heatmap = make_heatmap(
                probability_map
            )

            column1, column2, column3 = (
                st.columns(3)
            )

            with column1:

                st.image(
                    image_rgb,
                    caption="Original Image",
                    width="stretch",
                )

            with column2:

                st.image(
                    (
                        mask * 255
                    ).astype(np.uint8),
                    caption="Predicted Mask",
                    width="stretch",
                )

            with column3:

                st.image(
                    overlay,
                    caption="Overlay",
                    width="stretch",
                )

            st.subheader(
                "Additional View"
            )

            st.image(
                heatmap,
                caption=(
                    "Defect Probability "
                    "Heatmap"
                ),
                width="stretch",
            )

            st.subheader(
                "Segmentation Metrics"
            )

            st.metric(
                "Defect Area Ratio",
                f"{defect_ratio * 100:.2f}%",
            )

            if defect_ratio < 0.01:

                st.success(
                    "The predicted mask covers less than 1% of the image. "
                    "Small defects may still be present."
                )

            else:

                st.warning(
                    "The predicted mask covers at least 1% of the image. "
                    "Inspect the highlighted region."
                )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Local thesis demo — "
    "MobileNetV2 Classification + "
    "U-Net ResNet18 Segmentation"
)