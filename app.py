import numpy as np
import streamlit as st
import keras
from PIL import Image, ImageOps


@st.cache_resource
def load_model():
    return keras.models.load_model("apple_model.keras")


st.title("🍎 AI Apple Freshness Checker")
st.write("Oru apple photo upload pannunga.")

file = st.file_uploader("Apple photo", type=["jpg", "jpeg", "png"])

if file:
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    st.image(image, width=300)

    small = image.resize((224, 224), Image.Resampling.BILINEAR)
    batch = np.expand_dims(np.array(small, dtype="float32"), axis=0)
    score = float(load_model().predict(batch)[0][0])  # 0 = fresh, 1 = rotten

    if score < 0.5:
        st.success(f"FRESH apple ✅  (model score: {(1 - score) * 100:.1f}%)")
    else:
        st.error(f"ROTTEN apple ❌  (model score: {score * 100:.1f}%)")

    st.caption(
        "Photo-la veliya theriyaradha mattum vechu solludhu. "
        "Saapida safe-a nu idhu uruthi pannaadhu."
    )
