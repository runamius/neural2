from model import HopfieldNet
from train import train_model, evaluate_model


def run_experiments(X_train, y_train, X_val, y_val, X_test, y_test, K=None):
    input_size = X_train.shape[1]

    results = []

    print("\nЭКСПЕРИМЕНТ: Hopfield (разное число итераций восстановления)")

    steps_list = [1, 3, 5, 10, 20]

    for steps in steps_list:
        print(f"\n--- steps = {steps} ---")

        model = HopfieldNet(input_size)

        prototypes, labels = train_model(model, X_train, y_train)

        test_acc = evaluate_model(
            model, X_test, y_test, prototypes, labels, steps
        )

        print(f"  >>> Точность: {test_acc:.4f}")

        results.append(
            {
                "experiment": "steps",
                "param": steps,
                "test_acc": test_acc,
                "model": model,
                "prototypes": prototypes,
                "labels": labels,
            }
        )

    best = max(results, key=lambda r: r["test_acc"])

    print(
        f"\nЛучший результат: steps={best['param']}, точность={best['test_acc']:.4f}"
    )

    return results