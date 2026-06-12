"""
NutriPortion: Vision-Based Carb Planner
========================================
Core system menggunakan Streamlit + YOLOv8 (Ultralytics).
Fokus: fungsionalitas ML pipeline, data flow, dan logika kalkulasi nutrisi.

Author  : Backend & ML Engineer Portfolio
Stack   : Python 3.10+, Streamlit, Ultralytics YOLOv8, OpenCV, PIL
"""

import io
import logging
from typing import Optional

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# LOGGING SETUP
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. CONSTANTS & NUTRITION DATABASE
# ---------------------------------------------------------------------------

# Subset kelas COCO yang relevan sebagai makanan
FOOD_CLASSES_COCO: set[str] = {
    "apple", "banana", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake",
}

# Database nutrisi per 100 gram  →  {nama: {kalori_kcal, karbo_g, protein_g, lemak_g}}
NUTRITION_DB: dict[str, dict] = {
    # --- Detectable by YOLO (COCO) ---
    "apple":     {"kalori": 52,  "karbo": 14.0, "protein": 0.3, "lemak": 0.2},
    "banana":    {"kalori": 89,  "karbo": 23.0, "protein": 1.1, "lemak": 0.3},
    "sandwich":  {"kalori": 250, "karbo": 30.0, "protein": 12.0,"lemak": 10.0},
    "orange":    {"kalori": 47,  "karbo": 12.0, "protein": 0.9, "lemak": 0.1},
    "broccoli":  {"kalori": 34,  "karbo": 7.0,  "protein": 2.8, "lemak": 0.4},
    "carrot":    {"kalori": 41,  "karbo": 10.0, "protein": 0.9, "lemak": 0.2},
    "hot dog":   {"kalori": 290, "karbo": 2.0,  "protein": 11.0,"lemak": 26.0},
    "pizza":     {"kalori": 266, "karbo": 33.0, "protein": 11.0,"lemak": 10.0},
    "donut":     {"kalori": 452, "karbo": 51.0, "protein": 5.0, "lemak": 25.0},
    "cake":      {"kalori": 347, "karbo": 53.0, "protein": 4.0, "lemak": 13.0},
    # --- Staple carb sources (untuk kalkulasi ekuivalen) ---
    "Nasi Putih":     {"kalori": 130, "karbo": 28.0, "protein": 2.7, "lemak": 0.3},
    "Kentang Rebus":  {"kalori": 87,  "karbo": 20.0, "protein": 1.9, "lemak": 0.1},
    "Roti Tawar":     {"kalori": 265, "karbo": 49.0, "protein": 9.0, "lemak": 3.2},
    "Oatmeal":        {"kalori": 68,  "karbo": 12.0, "protein": 2.4, "lemak": 1.4},
    "Ubi Rebus":      {"kalori": 86,  "karbo": 20.0, "protein": 1.6, "lemak": 0.1},
}

# Sumber karbohidrat yang digunakan sebagai referensi ekuivalen
CARB_STAPLES: list[str] = [
    "Nasi Putih", "Kentang Rebus", "Roti Tawar", "Oatmeal", "Ubi Rebus"
]

# Default asumsi porsi (gram) saat objek terdeteksi tapi ukuran tidak diketahui
DEFAULT_PORTION_GRAM: int = 150

# ---------------------------------------------------------------------------
# 2. MODEL MANAGEMENT
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Memuat model YOLOv8...")
def load_yolo_model(model_path: str = "yolov8n.pt") -> YOLO:
    """
    Load YOLOv8 model sekali dan cache di memory Streamlit.
    `@st.cache_resource` memastikan model tidak di-reload tiap rerun.
    """
    logger.info("Loading YOLOv8 model dari: %s", model_path)
    model = YOLO(model_path)
    logger.info("Model berhasil dimuat. Classes tersedia: %d", len(model.names))
    return model


# ---------------------------------------------------------------------------
# 3. IMAGE PROCESSING & INFERENCE
# ---------------------------------------------------------------------------

def bytes_to_pil(image_bytes: bytes) -> Image.Image:
    """Konversi raw bytes (dari st.camera_input / st.file_uploader) ke PIL Image."""
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """PIL RGB → OpenCV BGR array (format yang dibutuhkan beberapa operasi CV2)."""
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def run_inference(model: YOLO, pil_image: Image.Image, conf_threshold: float = 0.35):
    """
    Jalankan YOLOv8 inference pada PIL Image.

    Returns
    -------
    results     : list[ultralytics.engine.results.Results]
    detections  : list[dict]  — parsed detection metadata
    annotated   : np.ndarray  — BGR image dengan bounding box dari results.plot()
    """
    logger.info("Menjalankan inference dengan conf_threshold=%.2f", conf_threshold)
    results = model.predict(source=pil_image, conf=conf_threshold, verbose=False)

    detections: list[dict] = []
    if results and results[0].boxes is not None:
        boxes = results[0].boxes
        names = model.names  # {id: class_name}

        for i, box in enumerate(boxes):
            cls_id    = int(box.cls[0].item())
            cls_name  = names[cls_id]
            conf      = float(box.conf[0].item())
            xyxy      = box.xyxy[0].tolist()   # [x1, y1, x2, y2]

            detection = {
                "index":      i,
                "class_id":   cls_id,
                "class_name": cls_name,
                "confidence": round(conf, 4),
                "bbox_xyxy":  [round(v, 1) for v in xyxy],
            }
            detections.append(detection)
            logger.info(
                "Detected [%d] %s conf=%.3f bbox=%s",
                cls_id, cls_name, conf, xyxy
            )

    # Gambar bounding box langsung via Ultralytics built-in plotter
    annotated_bgr = results[0].plot()   # returns BGR np.ndarray
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    return results, detections, annotated_rgb


# ---------------------------------------------------------------------------
# 4. FOOD EXTRACTION & FALLBACK LOGIC
# ---------------------------------------------------------------------------

def extract_food_detections(detections: list[dict]) -> list[dict]:
    """
    Filter detections hanya untuk objek yang masuk FOOD_CLASSES_COCO
    dan ada di NUTRITION_DB.
    """
    food_items = [
        d for d in detections
        if d["class_name"] in FOOD_CLASSES_COCO
        and d["class_name"] in NUTRITION_DB
    ]
    logger.info(
        "Food detections: %d dari total %d detections",
        len(food_items), len(detections)
    )
    return food_items


def get_detected_or_fallback(
    food_detections: list[dict],
    manual_choice: Optional[str] = None
) -> tuple[str, str]:
    """
    Logika fallback:
    - Jika ada food detection → pakai deteksi pertama dengan confidence tertinggi.
    - Jika tidak ada → pakai pilihan manual dari selectbox.

    Returns
    -------
    food_name : str
    source    : str  — 'detection' | 'manual'
    """
    if food_detections:
        # Ambil deteksi dengan confidence tertinggi
        best = max(food_detections, key=lambda d: d["confidence"])
        return best["class_name"], "detection"
    elif manual_choice:
        return manual_choice, "manual"
    else:
        return "apple", "default"   # ultimate fallback


# ---------------------------------------------------------------------------
# 5. NUTRITION CALCULATOR
# ---------------------------------------------------------------------------

def get_nutrition(food_name: str, portion_gram: float) -> dict:
    """
    Hitung nilai nutrisi untuk food_name seberat portion_gram gram.

    Returns dict berisi total kalori, karbo, protein, lemak.
    """
    if food_name not in NUTRITION_DB:
        logger.warning("'%s' tidak ada di NUTRITION_DB, fallback ke apple.", food_name)
        food_name = "apple"

    per100 = NUTRITION_DB[food_name]
    ratio  = portion_gram / 100.0

    return {
        "food_name":   food_name,
        "portion_g":   portion_gram,
        "kalori_kcal": round(per100["kalori"] * ratio, 1),
        "karbo_g":     round(per100["karbo"]  * ratio, 1),
        "protein_g":   round(per100["protein"] * ratio, 1),
        "lemak_g":     round(per100["lemak"]   * ratio, 1),
    }


def calculate_equivalent_portions(
    target_kcal: float,
    staples: list[str] = CARB_STAPLES
) -> list[dict]:
    """
    Hitung berapa gram setiap staple carb yang setara dengan target_kcal kalori.

    Rumus: gram_ekuivalen = (target_kcal / kalori_per_100g) × 100

    Returns list of dicts, satu per staple.
    """
    results = []
    for staple in staples:
        if staple not in NUTRITION_DB:
            continue
        kcal_per_100g = NUTRITION_DB[staple]["kalori"]
        if kcal_per_100g <= 0:
            continue

        equiv_gram   = round((target_kcal / kcal_per_100g) * 100, 1)
        equiv_karbo  = round(NUTRITION_DB[staple]["karbo"] * (equiv_gram / 100), 1)

        results.append({
            "Staple Karbohidrat": staple,
            "Kalori Target (kcal)": round(target_kcal, 1),
            "Ekuivalen (gram)": equiv_gram,
            "Karbo dalam Porsi Ekuivalen (g)": equiv_karbo,
            "Kalori per 100g": kcal_per_100g,
        })
        logger.info(
            "Ekuivalen %s: %.1fg untuk %.1f kcal", staple, equiv_gram, target_kcal
        )

    return results


# ---------------------------------------------------------------------------
# 6. STREAMLIT UI — MAIN APP
# ---------------------------------------------------------------------------

def render_sidebar() -> tuple[float, int]:
    """Render sidebar controls, return (conf_threshold, portion_gram)."""
    st.sidebar.title("Parameter")
    st.sidebar.markdown("---")

    conf_threshold = st.sidebar.slider(
        label="Confidence Threshold YOLO",
        min_value=0.10,
        max_value=0.95,
        value=0.35,
        step=0.05,
        help="Minimum confidence score agar objek dianggap terdeteksi.",
    )

    portion_gram = st.sidebar.number_input(
        label="Estimasi Porsi (gram)",
        min_value=10,
        max_value=1000,
        value=DEFAULT_PORTION_GRAM,
        step=10,
        help="Asumsi berat porsi makanan yang terdeteksi (dalam gram).",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Food Classes (COCO):**")
    st.sidebar.write(sorted(FOOD_CLASSES_COCO))

    return conf_threshold, int(portion_gram)


def render_detection_log(detections: list[dict]) -> None:
    """Tampilkan raw detection log sebagai validasi backend."""
    with st.expander("🔍 Raw Detection Log (Backend Validation)", expanded=True):
        if not detections:
            st.info("Tidak ada objek terdeteksi.")
            return

        st.write(f"**Total objek terdeteksi:** {len(detections)}")
        for d in detections:
            tag = "[Food]" if d["class_name"] in FOOD_CLASSES_COCO else "[Box]"
            st.write(
                f"{tag} `[{d['index']}]` **{d['class_name']}** "
                f"| conf: `{d['confidence']}` "
                f"| bbox: `{d['bbox_xyxy']}`"
            )


def render_nutrition_results(
    nutrition: dict,
    equiv_table: list[dict],
    source: str,
) -> None:
    """Tampilkan hasil kalkulasi nutrisi dan tabel ekuivalen."""
    st.subheader("Hasil Kalkulasi Nutrisi")

    source_label = "Auto-Detected" if source == "detection" else "Manual / Fallback"
    st.write(f"**Sumber Data:** {source_label}")
    st.write(f"**Makanan:** `{nutrition['food_name']}` | **Porsi:** `{nutrition['portion_g']}g`")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Kalori",  f"{nutrition['kalori_kcal']} kcal")
    col2.metric("Karbo",   f"{nutrition['karbo_g']} g")
    col3.metric("Protein", f"{nutrition['protein_g']} g")
    col4.metric("Lemak",   f"{nutrition['lemak_g']} g")

    st.markdown("---")
    st.subheader("Porsi Ekuivalen Karbohidrat")
    st.caption(
        f"Berapa gram staple karbohidrat yang setara dengan "
        f"**{nutrition['kalori_kcal']} kcal** dari `{nutrition['food_name']}`?"
    )

    if equiv_table:
        st.dataframe(
            equiv_table,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.warning("Tidak ada data ekuivalen.")


def main() -> None:
    # ── App config ──────────────────────────────────────────────────────────
    st.set_page_config(
        page_title="NutriPortion — Vision-Based Carb Planner",
        layout="wide",
    )

    st.title("NutriPortion: Vision-Based Carb Planner")
    st.caption(
        "Pipeline: Camera / Upload → YOLOv8 Inference → "
        "Nutrition Lookup → Carb Equivalent Calculator"
    )

    # ── Sidebar ─────────────────────────────────────────────────────────────
    conf_threshold, portion_gram = render_sidebar()

    # ── Load Model ──────────────────────────────────────────────────────────
    model = load_yolo_model("yolov8n.pt")

    # ── Input Source ────────────────────────────────────────────────────────
    st.subheader("Input Gambar")
    input_mode = st.radio(
        "Pilih sumber gambar:",
        options=["Kamera (Live)", "Upload File"],
        horizontal=True,
    )

    image_bytes: Optional[bytes] = None

    if input_mode == "Kamera (Live)":
        camera_frame = st.camera_input("Ambil foto makanan")
        if camera_frame is not None:
            image_bytes = camera_frame.getvalue()
        else:
            st.info("Aktifkan kamera dan ambil foto untuk memulai analisis.")

    else:  # Upload File
        uploaded_file = st.file_uploader(
            "Upload gambar makanan",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded_file is not None:
            image_bytes = uploaded_file.read()

    # ── Main Processing Pipeline ─────────────────────────────────────────────
    if image_bytes is None:
        st.stop()   # Tunggu input gambar

    # --- Step 1: Decode image ---
    try:
        pil_image = bytes_to_pil(image_bytes)
        logger.info("Image decoded: size=%s, mode=%s", pil_image.size, pil_image.mode)
    except Exception as exc:
        st.error(f"Gagal membaca gambar: {exc}")
        logger.exception("Image decode error")
        st.stop()

    # --- Step 2: YOLOv8 Inference ---
    with st.spinner("Menjalankan YOLOv8 inference..."):
        try:
            _, detections, annotated_rgb = run_inference(
                model, pil_image, conf_threshold
            )
        except Exception as exc:
            st.error(f"Inference gagal: {exc}")
            logger.exception("Inference error")
            st.stop()

    # --- Step 3: Display annotated image ---
    col_img, col_log = st.columns([2, 1])

    with col_img:
        st.subheader("Hasil Deteksi")
        st.image(annotated_rgb, caption="YOLOv8 Output (bbox + label + conf)", use_container_width=True)

    with col_log:
        render_detection_log(detections)

    st.markdown("---")

    # --- Step 4: Food extraction + fallback ---
    food_detections = extract_food_detections(detections)

    manual_choice: Optional[str] = None
    if not food_detections:
        st.warning(
            "Tidak ada objek makanan yang dikenali oleh model. "
            "Gunakan pilihan manual di bawah:"
        )
        food_options = [f for f in NUTRITION_DB if f not in CARB_STAPLES]
        manual_choice = st.selectbox(
            "Pilih makanan secara manual:",
            options=food_options,
            index=0,
        )

    food_name, source = get_detected_or_fallback(food_detections, manual_choice)
    logger.info("Makanan dipilih: '%s' via '%s'", food_name, source)

    # --- Step 5: Nutrition calculation ---
    nutrition    = get_nutrition(food_name, float(portion_gram))
    equiv_table  = calculate_equivalent_portions(nutrition["kalori_kcal"])

    # --- Step 6: Display results ---
    render_nutrition_results(nutrition, equiv_table, source)

    # --- Step 7: Raw data dump (debug / portfolio transparency) ---
    with st.expander("Raw Data Pipeline (Debug View)"):
        st.write("**Nutrition Dict:**")
        st.json(nutrition)
        st.write("**All Detections (raw):**")
        st.json(detections)
        st.write("**Food Detections:**")
        st.json(food_detections)


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()