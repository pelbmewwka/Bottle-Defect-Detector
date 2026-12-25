from anomalib.models import Patchcore
from anomalib.engine import Engine
from anomalib.visualization import ImageVisualizer


def main():
    model = Patchcore(
        visualizer=ImageVisualizer(
            fields=["image", "anomaly_map", "pred_mask"],
            overlay_fields=[
                ("image", ["anomaly_map"]),
                ("image", ["pred_mask"]),
            ],
            output_dir="./results/my_predictions",
        )
    )

    engine = Engine()

    print("Начинаем проверку изображений...")

    predictions = engine.predict(
        model=model,
        data_path="./my_images",
        ckpt_path="./results/Patchcore/MVTecAD/bottle/v12/weights/lightning/model.ckpt",
    )

    print("Обработка завершена.")
    print("Количество результатов:", len(predictions) if predictions else 0)

if __name__ == "__main__":
    main()
