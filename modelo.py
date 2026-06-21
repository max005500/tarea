import torch
import torch.nn as nn


class EBWFNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(10, 10, kernel_size=15),
            nn.BatchNorm2d(10),
            nn.ReLU(inplace=True),
            nn.Conv2d(10, 20, kernel_size=9),
            nn.BatchNorm2d(20),
            nn.ReLU(inplace=True),
            nn.Conv2d(20, 30, kernel_size=5),
            nn.BatchNorm2d(30),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(30, 40, kernel_size=3),
            nn.BatchNorm2d(40),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(40, 50, kernel_size=3),
            nn.BatchNorm2d(50),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=1),
        )

        # Calcular dimensión flatten automáticamente
        with torch.no_grad():
            dummy = torch.zeros(1, 10, 50, 50)
            n = self.features(dummy).flatten(1).shape[1]

        self.head = nn.Linear(n, 2)

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        return self.head(x)
