import torch
import torch.nn as nn


class InceptionResidualBlock(nn.Module):
    def __init__(self, in_channels, regularization=False, residual_scale=0.2, max_width=4):
        super().__init__()

        self.residual_scale = residual_scale

        # Branch widths scale with the input channels (1x at 64ch, 2x at 128ch,
        # 4x at 256ch and above) so deeper blocks are not bottlenecked
        w = min(max(1, in_channels // 64), max_width)

        # Branch 1: 1x1 convolution
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, 32 * w, kernel_size=1, padding=0, bias=not regularization),
            nn.BatchNorm2d(32 * w) if regularization else nn.Identity(),
            nn.ReLU(inplace=True)
        )

        # Branch 2: 1x1 -> 3x3 convolution
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, 32 * w, kernel_size=1, padding=0, bias=not regularization),
            nn.BatchNorm2d(32 * w) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(32 * w, 48 * w, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(48 * w) if regularization else nn.Identity(),
            nn.ReLU(inplace=True)
        )

        # Branch 3: 1x1 -> 3x3 -> 3x3 convolution
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, 16 * w, kernel_size=1, padding=0, bias=not regularization),
            nn.BatchNorm2d(16 * w) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(16 * w, 32 * w, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(32 * w) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(32 * w, 48 * w, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(48 * w) if regularization else nn.Identity(),
            nn.ReLU(inplace=True)
        )

        # Branch 4: larger receptive field, 1x1 -> 3x3 -> 3x3 convolution
        self.branch4 = nn.Sequential(
            nn.Conv2d(in_channels, 16 * w, kernel_size=1, padding=0, bias=not regularization),
            nn.BatchNorm2d(16 * w) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(16 * w, 32 * w, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(32 * w) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(32 * w, 32 * w, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(32 * w) if regularization else nn.Identity(),
            nn.ReLU(inplace=True)
        )

        # Project concatenated features ((32 + 48 + 48 + 32) * w = 160 * w) back to input channels
        self.conv_linear = nn.Sequential(
            nn.Conv2d(160 * w, in_channels, kernel_size=1, bias=not regularization),
            nn.BatchNorm2d(in_channels) if regularization else nn.Identity()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x

        # Parallel feature extraction, concatenated along channels
        out = torch.cat(
            [self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)],
            dim=1
        )

        out = self.conv_linear(out)

        # Scaled residual connection
        out = residual + self.residual_scale * out

        return self.relu(out)


class NonStandardCNN(nn.Module):
    """
    Input 256x256 -> output logits. Downsampling uses strided convolutions
    instead of max pooling.
    """

    def __init__(self, num_classes=29, regularization=False, dropout=0.5, residual_scale=0.2):
        super().__init__()

        # Block 1 (stem): 3 -> 64, 256x256 -> 64x64
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=not regularization),
            nn.BatchNorm2d(32) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=not regularization),
            nn.BatchNorm2d(64) if regularization else nn.Identity(),
            nn.ReLU(inplace=True)
        )

        # Block 2: InceptionResidual(64), then 64 -> 128, 64x64 -> 32x32
        self.block2 = nn.Sequential(
            InceptionResidualBlock(64, regularization, residual_scale),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=not regularization),
            nn.BatchNorm2d(128) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(128) if regularization else nn.Identity(),
            nn.ReLU(inplace=True)
        )

        # Block 3: 2x InceptionResidual(128), then 128 -> 256, 32x32 -> 16x16
        self.block3 = nn.Sequential(
            InceptionResidualBlock(128, regularization, residual_scale),
            InceptionResidualBlock(128, regularization, residual_scale),

            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=not regularization),
            nn.BatchNorm2d(256) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(256) if regularization else nn.Identity(),
            nn.ReLU(inplace=True)
        )

        # Block 4: InceptionResidual(256), then 256 -> 512 (16x16 -> 8x8),
        # followed by InceptionResidual(512)
        self.block4 = nn.Sequential(
            InceptionResidualBlock(256, regularization, residual_scale),

            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=not regularization),
            nn.BatchNorm2d(512) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=not regularization),
            nn.BatchNorm2d(512) if regularization else nn.Identity(),
            nn.ReLU(inplace=True),

            InceptionResidualBlock(512, regularization, residual_scale)
        )

        # Final pooling
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Classification layers (same as StandardCNN)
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

        x = self.pool(x)
        x = self.classifier(x)

        return x
