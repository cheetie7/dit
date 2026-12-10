"""IQL heads with configurable shared or separate visual encoders."""

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .vision import ResNet18Backbone


@dataclass
class IQLCriticConfig:
    num_cameras: int
    state_dim: int
    action_dim: int
    action_horizon: int
    hidden_dims: tuple[int, ...] = (256, 256)
    pretrained: bool = True
    vision_encoder_mode: str = "shared_frozen"
    vision_feature_mode: str = "avg_pool_2x2"

    def __post_init__(self):
        if self.vision_encoder_mode not in ("shared_frozen", "separate_trainable", "shared_trainable"):
            raise ValueError(f"Unknown vision_encoder_mode: {self.vision_encoder_mode!r}")
        if self.vision_feature_mode not in ("avg_pool_2x2", "spatial_softmax", "avg_pool_1x1"):
            raise ValueError(f"Unknown vision_feature_mode: {self.vision_feature_mode!r}")
        if self.vision_feature_mode == "spatial_softmax" and self.vision_encoder_mode != "separate_trainable":
            raise ValueError("spatial_softmax requires vision_encoder_mode=separate_trainable")
        if (self.vision_feature_mode == "avg_pool_1x1") != (self.vision_encoder_mode == "shared_trainable"):
            raise ValueError("avg_pool_1x1 and shared_trainable must be used together")


class MultiCameraVisualEncoder(nn.Module):
    """Encode each RGB camera with its own ResNet and concatenate pooled features."""

    def __init__(self, num_cameras, pretrained):
        super().__init__()
        self.backbones = nn.ModuleList(
            ResNet18Backbone(pretrained=pretrained, mode="all") for _ in range(num_cameras)
        )

    def forward(self, images):
        features = [F.adaptive_avg_pool2d(backbone(image), 1).flatten(1)
                    for backbone, image in zip(self.backbones, images.unbind(dim=1), strict=True)]
        return torch.cat(features, dim=1)


class SpatialSoftmax(nn.Module):
    """Temperature-1 spatial expectations, ordered (x0, y0, x1, y1, ...)."""

    def forward(self, features):
        height, width = features.shape[-2:]
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, height, device=features.device, dtype=features.dtype),
            torch.linspace(-1, 1, width, device=features.device, dtype=features.dtype),
            indexing="ij",
        )
        probabilities = features.flatten(2).softmax(dim=-1)
        expected_x = (probabilities * x.flatten()).sum(-1)
        expected_y = (probabilities * y.flatten()).sum(-1)
        return torch.stack((expected_x, expected_y), dim=-1).flatten(1)


class SpatialVisualEncoder(nn.Module):
    """Camera-ordered RGB channel stacking -> ResNet -> spatial coordinates -> 50D."""

    def __init__(self, num_cameras, pretrained):
        super().__init__()
        self.backbone = ResNet18Backbone(pretrained=pretrained, mode="all")
        rgb_conv = self.backbone.body["conv1"]
        stacked_conv = nn.Conv2d(
            3 * num_cameras, rgb_conv.out_channels, rgb_conv.kernel_size,
            stride=rgb_conv.stride, padding=rgb_conv.padding, bias=False,
        )
        with torch.no_grad():
            stacked_conv.weight.copy_(rgb_conv.weight.repeat(1, num_cameras, 1, 1) / num_cameras)
        self.backbone.body["conv1"] = stacked_conv
        self.spatial_softmax = SpatialSoftmax()
        self.projection = nn.Sequential(nn.Linear(1024, 50), nn.LayerNorm(50), nn.Tanh())

    def forward(self, images):
        maps = self.backbone(images.flatten(1, 2))
        return self.projection(self.spatial_softmax(maps))


def _head(input_dim, hidden_dims, *, normalized=False):
    layers = []
    for width in hidden_dims:
        layers.append(nn.Linear(input_dim, width))
        if normalized:
            layers.extend((nn.LayerNorm(width), nn.GELU()))
        else:
            layers.append(nn.ReLU())
        input_dim = width
    return nn.Sequential(*layers, nn.Linear(input_dim, 1), nn.Flatten(0, 1))


class IQLCritic(nn.Module):
    def __init__(self, config: IQLCriticConfig):
        super().__init__()
        self.config = config
        shared_trainable = config.vision_encoder_mode == "shared_trainable"
        if config.vision_encoder_mode == "shared_frozen":
            # Keep the original state_dict keys for old checkpoints.
            self.backbone = ResNet18Backbone(pretrained=config.pretrained, mode="frozen").eval()
        elif shared_trainable:
            self.backbone = MultiCameraVisualEncoder(config.num_cameras, config.pretrained)
            self.target_backbone = deepcopy(self.backbone).requires_grad_(False).eval()
        else:
            def encoder():
                if config.vision_feature_mode == "spatial_softmax":
                    return SpatialVisualEncoder(config.num_cameras, config.pretrained)
                return ResNet18Backbone(pretrained=config.pretrained, mode="all")

            self.q_backbone = encoder()
            self.v_backbone = encoder()
            self.target_backbone = deepcopy(self.q_backbone).requires_grad_(False).eval()
        visual_dim = {"spatial_softmax": 50, "avg_pool_2x2": config.num_cameras * 512 * 4,
                      "avg_pool_1x1": config.num_cameras * 512}[config.vision_feature_mode]
        obs_dim = visual_dim + config.state_dim
        q_dim = obs_dim + config.action_horizon * (config.action_dim + 1)
        self.v = _head(obs_dim, config.hidden_dims, normalized=shared_trainable)
        self.q = nn.ModuleList(_head(q_dim, config.hidden_dims, normalized=shared_trainable) for _ in range(2))
        self.target_q = deepcopy(self.q).requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        if self.config.vision_encoder_mode == "shared_frozen":
            self.backbone.eval()
        else:
            self.target_backbone.eval()
        self.target_q.eval()
        return self

    def encode(self, observation, *, branch="q", target=False):
        frozen = self.config.vision_encoder_mode == "shared_frozen"
        if target and not frozen:
            backbone = self.target_backbone
        elif self.config.vision_encoder_mode == "separate_trainable":
            backbone = self.v_backbone if branch == "v" else self.q_backbone
        else:
            backbone = self.backbone
        images = observation["images"]
        with torch.set_grad_enabled(torch.is_grad_enabled() and not frozen and not target):
            if self.config.vision_feature_mode == "avg_pool_2x2":
                maps = backbone(images.flatten(0, 1))
                visual = F.adaptive_avg_pool2d(maps, (2, 2)).reshape(images.shape[0], -1)
            else:
                visual = backbone(images)
        return torch.cat((visual, observation["state"]), dim=1)

    def action_values(self, features, action, padding, *, target=False):
        masked_action = action.masked_fill(padding.unsqueeze(-1), 0)
        inputs = torch.cat((features, masked_action.flatten(1), padding.to(features.dtype)), dim=1)
        return tuple(head(inputs) for head in (self.target_q if target else self.q))

    def value_parameters(self):
        yield from self.v.parameters()
        if self.config.vision_encoder_mode == "separate_trainable":
            yield from self.v_backbone.parameters()

    def q_parameters(self):
        yield from self.q.parameters()
        if self.config.vision_encoder_mode == "separate_trainable":
            yield from self.q_backbone.parameters()

    @torch.no_grad()
    def update_target(self, rate):
        for target, online in zip(self.target_q.parameters(), self.q.parameters()):
            target.lerp_(online, rate)
        if self.config.vision_encoder_mode != "shared_frozen":
            backbone = self.q_backbone if self.config.vision_encoder_mode == "separate_trainable" else self.backbone
            for target, online in zip(self.target_backbone.parameters(), backbone.parameters()):
                target.lerp_(online, rate)
            # FrozenBatchNorm statistics stay fixed.
            for target, online in zip(self.target_backbone.buffers(), backbone.buffers()):
                target.copy_(online)

    @torch.no_grad()
    def advantage(self, batch):
        features = self.encode(batch["observation"], target=True)
        q1, q2 = self.action_values(features, batch["action"], batch["action_is_pad"], target=True)
        return torch.minimum(q1, q2) - self.v(self.encode(batch["observation"], branch="v"))
