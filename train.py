import torch
from sklearn.metrics import accuracy_score


def preprocess_for_hopfield(X):
    X = torch.tensor(X, dtype=torch.float32)
    X = (X > 0.5).float()
    X = X * 2 - 1  # -> {-1, +1}
    return X


def train_model(model, X_train, y_train):
    X = preprocess_for_hopfield(X_train)
    y = torch.tensor(y_train)

    prototypes = []
    labels = []

    for cls in torch.unique(y):
        # Берём усреднённый прототип по всем примерам класса (более устойчиво к шуму)
        class_mask = y == cls
        mean_pattern = X[class_mask].mean(dim=0)
        prototype = torch.sign(mean_pattern)
        prototypes.append(prototype)
        labels.append(cls.item())

    prototypes = torch.stack(prototypes)  # [N, D]

    model.train_patterns(prototypes)

    return prototypes, labels


def predict(model, X, prototypes, labels, steps=5):
    X = preprocess_for_hopfield(X)

    preds = []

    for x in X:
        restored = model(x, steps=steps)

        sims = torch.matmul(prototypes, restored)
        pred = labels[torch.argmax(sims)]

        preds.append(pred)

    return preds


def evaluate_model(model, X, y, prototypes, labels, steps=5):
    preds = predict(model, X, prototypes, labels, steps=steps)
    acc = accuracy_score(y, preds)
    return acc