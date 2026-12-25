from anomalib.data import MVTecAD
from anomalib.models import Patchcore
from anomalib.engine import Engine
from anomalib.visualization import ImageVisualizer


def main():
    datamodule = MVTecAD(
        root="./datasets",
        category="bottle",
        num_workers=0
    )

    model = Patchcore(
    visualizer=ImageVisualizer(
        output_dir="./results/visualizations"
    )
)

    engine = Engine()

    print("Начинаем обучение...")
    engine.fit(
        model=model,
        datamodule=datamodule
    )

    print("Проверяем модель...")
    results = engine.test(
        model=model,
        datamodule=datamodule
    )

    print("Результаты:", results)
    print("Работа завершена.")


if __name__ == "__main__":
    main()
