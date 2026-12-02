"""
WeldEye — Streamlit Web Interface
Run: streamlit run app/app.py
"""
import streamlit as st
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from preprocess import preprocess_weld_image

# --- Config ---
MODEL_PATH = "runs/weld/train/weights/best.pt"
CONFIDENCE = 0.25

SEVERITY = {
    "crack":          ("Critical", "🔴"),
    "porosity":       ("Major", "🟠"),
    "undercut":       ("Moderate", "🟡"),
    "lack of fusion": ("Critical", "🔴"),
    "spatter":        ("Minor", "🟢"),
    "good weld":      ("Pass", "✅"),
    "Bad Weld":       ("Defect", "🔴"),
    "Defect":         ("Defect", "🔴"),
    "Good Weld":      ("Pass", "✅"),
    "Good weld":      ("Pass", "✅"),
}


@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)


def main():
    st.set_page_config(page_title="WeldEye", page_icon="🔍", layout="wide")
    st.title("🔍 WeldEye — AI Weld Defect Detection")
    st.caption("Upload a weld photo to detect and classify defects")

    # Sidebar
    with st.sidebar:
        st.header("Settings")
        conf_threshold = st.slider("Confidence threshold", 0.1, 0.9, CONFIDENCE, 0.05)
        use_preprocess = st.checkbox("Apply image preprocessing", value=True)
        st.markdown("---")
        st.markdown("**Defect classes:**")
        st.markdown("🔴 Crack, Lack of fusion (Critical)")
        st.markdown("🟠 Porosity (Major)")
        st.markdown("🟡 Undercut (Moderate)")
        st.markdown("🟢 Spatter (Minor)")
        st.markdown("✅ Good weld (Pass)")

    # Upload
    uploaded = st.file_uploader("Upload weld image", type=["jpg", "jpeg", "png", "bmp"])

    if uploaded is not None:
        # Read image
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original")
            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)

        # Preprocess
        if use_preprocess:
            img_input = preprocess_weld_image(img)
        else:
            img_input = img

        # Detect
        model = load_model()
        results = model(img_input, conf=conf_threshold)[0]

        with col2:
            st.subheader("Detection Result")
            annotated = results.plot()
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

        # Results table
        st.markdown("---")
        st.subheader("Inspection Report")

        defects = []
        for box in results.boxes:
            cls_name = results.names[int(box.cls[0])]
            conf_val = float(box.conf[0])
            sev, icon = SEVERITY.get(cls_name, ("Unknown", "❓"))
            defects.append({
                "Icon": icon,
                "Defect": cls_name,
                "Confidence": f"{conf_val:.1%}",
                "Severity": sev,
            })

        if defects:
            n_defects = len([d for d in defects if d["Severity"] != "Pass"])
            if n_defects > 0:
                st.error(f"⚠️ {n_defects} defect(s) found!")
            else:
                st.success("✅ All welds passed inspection")
            st.table(defects)
        else:
            st.warning("No objects detected. Try lowering the confidence threshold.")


if __name__ == "__main__":
    main()
