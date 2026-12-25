import shutil
import tempfile
from pathlib import Path

import streamlit as st

from anomalib.models import Patchcore
from anomalib.engine import Engine
from anomalib.visualization import ImageVisualizer

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT = (
    BASE_DIR
    / "results"
    / "Patchcore"
    / "MVTecAD"
    / "bottle"
    / "v12"
    / "weights"
    / "lightning"
    / "model.ckpt"
)

OUTPUT_DIR = BASE_DIR / "results" / "app_predictions"

st.set_page_config(
    page_title="Bottle Defect Detector",
    page_icon="🔍",
)

st.title("🔍 Bottle Defect Detector")

st.write(
    "Загрузите фотографию бутылки, "
    "чтобы проверить её на наличие аномалий."
)

st.info(
    "Модель обучена на категории bottle из MVTec AD. "
    "На бутылках, сильно отличающихся от обучающих "
    "изображений, результаты могут быть неточными."
)

uploaded_file = st.file_uploader(
    "Выберите фотографию",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:

    st.subheader("Исходное изображение")
    st.image(uploaded_file)

    if st.button("Анализировать", type="primary"):

        if not CHECKPOINT.exists():
            st.error("Файл обученной модели не найден!")
            st.stop()

        try:
            suffix = Path(uploaded_file.name).suffix.lower()

            with tempfile.TemporaryDirectory() as temp_dir:

                image_path = Path(temp_dir) / f"image{suffix}"
                image_path.write_bytes(uploaded_file.getvalue())

                if OUTPUT_DIR.exists():
                    shutil.rmtree(OUTPUT_DIR)

                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

                visualizer = ImageVisualizer(
                    fields=[
                        "image",
                        "anomaly_map",
                        "pred_mask",
                    ],
                    overlay_fields=[
                        ("image", ["anomaly_map"]),
                        ("image", ["pred_mask"]),
                    ],
                    output_dir=str(OUTPUT_DIR),
                )

                model = Patchcore(
                    visualizer=visualizer
                )

                engine = Engine()

                with st.spinner("Анализируем изображение..."):

                    predictions = engine.predict(
                        model=model,
                        data_path=str(image_path),
                        ckpt_path=str(CHECKPOINT),
                    )

            result_files = list(OUTPUT_DIR.rglob("*.png"))
            result_files += list(OUTPUT_DIR.rglob("*.jpg"))
            result_files += list(OUTPUT_DIR.rglob("*.jpeg"))

            if result_files:
                st.success("Анализ завершён!")

                st.subheader("Результат анализа")

                st.image(
                    str(result_files[-1]),
                    caption="Результат обнаружения аномалий",
                )

                st.write(
                    "Изображение с результатом сохранено "
                    "в папке results/app_predictions."
                )

            else:
                st.warning(
                    "Предсказание выполнено, "
                    "но файл визуализации не найден."
                )

        except Exception as error:
            st.error("При анализе произошла ошибка.")
            st.exception(error)
