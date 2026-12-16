import torch.nn as nn


class StandardCNN(nn.Module):
    def __init__(self, num_classes=29, regularization=False, dropout=0.5):
        super().__init__()

        # Block 1: 3 input channels -> 32 output channels
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(32) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(32) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2)
        )

        # Block 2: 32 -> 64
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(64) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(64) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2)
        )

        # Block 3: 64 -> 128
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(128) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(128) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2)
        )

        # Block 4: 128 -> 256
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(256) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(256) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(256) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2)
        )

        # Block 5: 256 -> 512
        self.block5 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(512) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(512) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(512) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2)
        )

        # Block 6: 512 -> 512
        self.block6 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(512) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(512) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(512) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2)
        )

        # Final pooling
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Classification layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if regularization else nn.Identity(),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)

        x = self.pool(x)
        x = self.classifier(x)

        return x