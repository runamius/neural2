import matplotlib.pyplot as plt


def plot_results(results, label_map, X_test, y_test):
    _plot_steps(results)


def _plot_steps(results):
    steps = [r["param"] for r in results]
    accs = [r["test_acc"] for r in results]

    plt.figure(figsize=(8, 5))
    plt.plot(steps, accs, "bo-", linewidth=2)

    plt.xlabel("Число итераций (steps)")
    plt.ylabel("Точность")
    plt.title("Hopfield: влияние числа итераций восстановления")
    plt.grid(True)

    for s, a in zip(steps, accs):
        plt.text(s, a, f"{a:.3f}", ha="center", va="bottom")

    plt.tight_layout()
    plt.savefig("hopfield_steps.png", dpi=150)
    plt.show()