"""PyTorch reference blocks for the paper's LightNet/MSFAD architecture.

This is a clean-room implementation based on the published method description.
It is intended for inspection, prototyping, and shape testing. It does not
claim bit-for-bit parity with the authors' unpublished training code.
"""

from __future__ import annotations

from math import gcd

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _group_count(channels: int, max_groups: int = 8) -> int:
    """Return a valid grouped-convolution count no larger than max_groups."""
    return gcd(channels, max_groups)


class ConvBNAct(nn.Sequential):
    """Convolution followed by batch normalization and an optional activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
        activation: bool = True,
    ) -> None:
        padding = kernel_size // 2
        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if activation:
            layers.append(nn.ReLU6(inplace=True))
        super().__init__(*layers)


class InvertedResidual(nn.Module):
    """MobileNetV2 inverted residual block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        expand_ratio: int,
    ) -> None:
        super().__init__()
        hidden_channels = in_channels * expand_ratio
        self.use_residual = stride == 1 and in_channels == out_channels

        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.append(
                ConvBNAct(in_channels, hidden_channels, kernel_size=1)
            )

        layers.extend(
            [
                ConvBNAct(
                    hidden_channels,
                    hidden_channels,
                    kernel_size=3,
                    stride=stride,
                    groups=hidden_channels,
                ),
                ConvBNAct(
                    hidden_channels,
                    out_channels,
                    kernel_size=1,
                    activation=False,
                ),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, inputs: Tensor) -> Tensor:
        outputs = self.block(inputs)
        if self.use_residual:
            return inputs + outputs
        return outputs


class MobileNetV2Encoder(nn.Module):
    """MobileNetV2 encoder truncated at 16x spatial downsampling."""

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        self.stem = ConvBNAct(
            in_channels, 32, kernel_size=3, stride=2
        )

        self.to_4x = nn.Sequential(
            InvertedResidual(32, 16, stride=1, expand_ratio=1),
            InvertedResidual(16, 24, stride=2, expand_ratio=6),
        )
        self.to_8x = nn.Sequential(
            InvertedResidual(24, 32, stride=2, expand_ratio=6),
            InvertedResidual(32, 32, stride=1, expand_ratio=6),
            InvertedResidual(32, 32, stride=1, expand_ratio=6),
        )
        self.to_16x = nn.Sequential(
            InvertedResidual(32, 64, stride=2, expand_ratio=6),
            InvertedResidual(64, 64, stride=1, expand_ratio=6),
            InvertedResidual(64, 64, stride=1, expand_ratio=6),
            InvertedResidual(64, 64, stride=1, expand_ratio=6),
            InvertedResidual(64, 96, stride=1, expand_ratio=6),
            InvertedResidual(96, 96, stride=1, expand_ratio=6),
            InvertedResidual(96, 96, stride=1, expand_ratio=6),
        )

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        features = self.stem(inputs)
        at_4x = self.to_4x(features)
        at_8x = self.to_8x(at_4x)
        at_16x = self.to_16x(at_8x)
        return at_4x, at_8x, at_16x


class SpatialAttention(nn.Module):
    """Spatial attention using channel-wise average/max pooling."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )

    def forward(self, inputs: Tensor) -> Tensor:
        average = torch.mean(inputs, dim=1, keepdim=True)
        maximum = torch.amax(inputs, dim=1, keepdim=True)
        attention = torch.sigmoid(self.conv(torch.cat((average, maximum), 1)))
        return inputs * attention


class ChannelAttention(nn.Module):
    """Channel attention with dual pooling and a bottleneck descriptor."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden_channels = max(1, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        average = F.adaptive_avg_pool2d(inputs, 1)
        maximum = F.adaptive_max_pool2d(inputs, 1)
        weights = torch.sigmoid(self.mlp(average) + self.mlp(maximum))
        return inputs * weights


class FEM(nn.Module):
    """Feature Enhancement Module from the paper."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = _group_count(channels)
        self.spatial_attention = SpatialAttention(kernel_size=7)
        self.channel_attention = ChannelAttention(channels)
        self.branches = nn.ModuleList(
            ConvBNAct(
                channels,
                channels,
                kernel_size=kernel_size,
                groups=groups,
            )
            for kernel_size in (3, 5, 7)
        )
        self.project = ConvBNAct(channels * 3, channels, kernel_size=1)

    def forward(self, inputs: Tensor) -> Tensor:
        attended = self.channel_attention(self.spatial_attention(inputs))
        responses = torch.cat(
            [branch(attended) for branch in self.branches], dim=1
        )
        return self.project(responses)


class UsB(nn.Module):
    """Lightweight upsampling block with bilinear resizing and grouped conv."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale_factor: int = 4,
    ) -> None:
        super().__init__()
        self.scale_factor = scale_factor
        groups = _group_count(in_channels)
        self.refine = ConvBNAct(
            in_channels,
            in_channels,
            kernel_size=3,
            groups=groups,
        )
        self.project = ConvBNAct(
            in_channels, out_channels, kernel_size=1
        )

    def forward(self, inputs: Tensor) -> Tensor:
        upsampled = F.interpolate(
            inputs,
            scale_factor=self.scale_factor,
            mode="bilinear",
            align_corners=False,
        )
        return self.project(self.refine(upsampled))


class IAGM(nn.Module):
    """Improved Attention Gate Module for cross-scale feature fusion."""

    def __init__(
        self,
        gating_channels: int,
        skip_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        self.gating_branch = ConvBNAct(
            gating_channels,
            out_channels,
            kernel_size=3,
            groups=_group_count(gating_channels),
        )
        self.skip_branch = ConvBNAct(
            skip_channels,
            out_channels,
            kernel_size=3,
            groups=_group_count(skip_channels),
        )
        self.attention = nn.Sequential(
            ConvBNAct(out_channels, out_channels, kernel_size=1),
            nn.Conv2d(out_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.fuse = ConvBNAct(out_channels, out_channels, kernel_size=3)

    def forward(self, gating: Tensor, skip: Tensor) -> Tensor:
        if gating.shape[-2:] != skip.shape[-2:]:
            gating = F.interpolate(
                gating,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        gating_features = self.gating_branch(gating)
        skip_features = self.skip_branch(skip)
        gated = torch.relu(gating_features + skip_features)
        weights = self.attention(gated)
        return self.fuse(skip_features * weights + gating_features)


class MSFAD(nn.Module):
    """Multi-Scale Feature Aggregation Decoder reference implementation."""

    def __init__(
        self,
        decoder_channels: int = 96,
        skip_channels: int = 24,
        output_channels: int = 32,
    ) -> None:
        super().__init__()
        self.feature_enhancement = FEM(decoder_channels)
        self.upsample = UsB(
            decoder_channels,
            decoder_channels,
            scale_factor=4,
        )
        self.attention_gate = IAGM(
            decoder_channels,
            skip_channels,
            decoder_channels,
        )
        self.final_fusion = ConvBNAct(
            decoder_channels,
            output_channels,
            kernel_size=3,
        )

    def forward(self, skip_4x: Tensor, encoder_16x: Tensor) -> Tensor:
        enhanced = self.feature_enhancement(encoder_16x)
        coarse = self.upsample(enhanced)
        fused = self.attention_gate(coarse, skip_4x)
        return self.final_fusion(fused)


class LightNet(nn.Module):
    """Lightweight crack-segmentation network with a 16x encoder."""

    def __init__(
        self,
        in_channels: int = 3,
        decoder_channels: int = 96,
        output_channels: int = 32,
    ) -> None:
        super().__init__()
        self.encoder = MobileNetV2Encoder(in_channels)
        self.decoder = MSFAD(
            decoder_channels=decoder_channels,
            skip_channels=24,
            output_channels=output_channels,
        )
        self.classifier = nn.Conv2d(output_channels, 1, kernel_size=1)

    def forward(self, inputs: Tensor) -> Tensor:
        skip_4x, _, encoder_16x = self.encoder(inputs)
        decoder = self.decoder(skip_4x, encoder_16x)
        logits = self.classifier(decoder)
        return F.interpolate(
            logits,
            size=inputs.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )


def count_trainable_parameters(model: nn.Module) -> int:
    """Count trainable scalar parameters."""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
