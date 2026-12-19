"""ConvNeXt-inspired 3D MRI encoder + MLP clinical branch, late (feature-level) fusion."""
import torch
import torch.nn as nn


class ConvNeXtBlock3D(nn.Module):
    """3D adaptation of a ConvNeXt block: 7x7x7 depthwise conv -> LayerNorm ->
    pointwise MLP (4x expansion, GELU).

    Note: unlike the original ConvNeXt block, this version has no residual
    connection, layer scale or stochastic depth. Kept as-is to match the
    reported experiments (see README, "Known limitations").
    """

    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv3d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 4, 1)  # B,C,D,H,W -> B,D,H,W,C
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        return x.permute(0, 4, 1, 2, 3)  # back to B,C,D,H,W


class ConvNeXtFusionModel(nn.Module):
    def __init__(self, tabular_dim, num_classes=3):
        super().__init__()
        # MRI branch: patchify stem (4x downsampling) + two ConvNeXt-style blocks
        self.stem = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=4, stride=4),
            nn.BatchNorm3d(32),
            nn.GELU(),
        )
        self.block1 = ConvNeXtBlock3D(32)
        self.block2 = ConvNeXtBlock3D(32)
        self.pool = nn.AdaptiveAvgPool3d(1)

        # Clinical branch
        self.tabular_branch = nn.Sequential(
            nn.Linear(tabular_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
        )

        # Fusion head
        self.classifier = nn.Sequential(
            nn.Linear(32 + 64, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, mri, tabular):
        x = self.stem(mri)
        x = self.block1(x)
        x = self.block2(x)
        x = self.pool(x).flatten(1)              # [B, 32]
        tab = self.tabular_branch(tabular)       # [B, 64]
        return self.classifier(torch.cat([x, tab], dim=1))
