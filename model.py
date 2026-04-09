import torch
import torch.nn as nn


class HopfieldNet(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size
        self.W = None  # матрица весов

    def train_patterns(self, patterns):
        """
        patterns: tensor [N, D] со значениями -1 / +1
        """
        N, D = patterns.shape
        W = torch.zeros((D, D))

        for p in patterns:
            p = p.view(-1, 1)
            W += p @ p.T

        W /= N
        W.fill_diagonal_(0)

        self.W = W

    def forward(self, x, steps=5):
        if self.W is None:
            raise RuntimeError("Модель не обучена: матрица весов не инициализирована.")

        x = x.clone()

        for _ in range(steps):
            x = torch.sign(x @ self.W)

        return x