from collections import OrderedDict
from einops import rearrange
from functools import partial
from pathlib import Path
from typing import List, Literal, Tuple, Union, Type

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cellembed.utils.models.SAM.utils import ViTCellViT
from cellembed.utils.models.SAM.image_encoder import ImageEncoderViT
from cellembed.utils.models.SAM.post_proc_cellvit import DetectionCellPostProcessor
from cellembed.utils.models.SAM.prompt_encoder import PromptEncoder  # 新增提示编码


def conv_norm_act(in_channels, out_channels, sz, norm, act="ReLU", depthwise=False):
    if norm == "None" or norm is None:
        norm_layer = nn.Identity()
    elif norm.lower() == "batch":
        norm_layer = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.05)
    elif norm.lower() == "instance":
        norm_layer = nn.InstanceNorm2d(out_channels, eps=1e-5, track_running_stats=False, affine=True)
    else:
        raise ValueError("Norm must be None, batch or instance")

    if act == "None" or act is None:
        act_layer = nn.Identity()
    elif act.lower() == "relu":
        act_layer = nn.ReLU(inplace=True)
    elif act.lower() == "relu6":
        act_layer = nn.ReLU6(inplace=True)
    elif act.lower() == "mish":
        act_layer = nn.Mish(inplace=True)
    else:
        raise ValueError("Act must be None, ReLU or Mish")

    if depthwise:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, sz, padding=sz // 2, groups=in_channels),
            norm_layer,
            act_layer,
        )
    else:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, sz, padding=sz // 2),
            norm_layer,
            act_layer,
        )


class Conv2DBlock(nn.Module):
    """Conv2DBlock: convolution followed by normalisation, activation, and optional dropout."""

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: int = 3,
            dropout: float = 0,
    ) -> None:
        super().__init__()

        norm = "BATCH"
        act = "ReLU"

        self.conv0 = conv_norm_act(in_channels, out_channels, 1, norm, act)
        self.conv1 = conv_norm_act(in_channels, out_channels, kernel_size, norm, act)
        self.conv2 = conv_norm_act(out_channels, out_channels, kernel_size, norm, act)
        self.conv3 = conv_norm_act(out_channels, out_channels, kernel_size, norm, act)
        self.conv4 = conv_norm_act(out_channels, out_channels, kernel_size, norm, act)

    def forward(self, x):
        proj = self.conv0(x)
        x = self.conv1(x)
        x = proj + self.conv2(x)
        x = x + self.conv4(self.conv3(x))
        return x


class Deconv2DBlock(nn.Module):
    """Deconvolution block: ConvTranspose2d + Conv2d + BN + ReLU + Dropout."""

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: int = 3,
            dropout: float = 0,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=2,
                stride=2,
                padding=0,
                output_padding=0,
            ),
            nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=1,
                padding=((kernel_size - 1) // 2),
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    """Decoder block with skip connections and stacked convolutional layers."""

    def __init__(
            self,
            in_channels,
            skip_channels,
            out_channels,
            norm="BATCH",
            act="ReLU",
            shallow=False,
    ):
        super().__init__()

        self.conv_transpose = nn.ConvTranspose2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=2,
            stride=2,
        )

        self.conv0 = conv_norm_act(out_channels, out_channels, 3, norm, act)
        self.conv_skip = conv_norm_act(skip_channels, out_channels, 1, norm, act)
        self.conv1 = conv_norm_act(out_channels, out_channels, 3, norm, act)
        self.conv2 = conv_norm_act(out_channels, out_channels, 3, norm, act)
        self.conv3 = conv_norm_act(out_channels, out_channels, 3, norm, act)
        self.conv4 = conv_norm_act(out_channels, out_channels, 3, norm, act)

        if shallow:
            self.conv3 = nn.Identity()

    def forward(self, x, skip=None):
        x = self.conv_transpose(x)
        proj = self.conv0(x)
        x = self.conv1(x)
        x = proj + self.conv2(x + self.conv_skip(skip))
        x = x + self.conv4(self.conv3(x))
        return x


class Decoder(nn.Module):
    """Full decoder consisting of multiple DecoderBlocks and a final output block."""

    def __init__(
            self,
            layers,
            out_channels,
            norm,
            act):
        super().__init__()

        if isinstance(out_channels, (list, tuple)):
            out_channels = [int(c[0] if isinstance(c, (list, tuple)) else c) for c in out_channels]
        else:
            out_channels = [int(out_channels)]
        assert all(isinstance(c, int) for c in out_channels)

        self.decoder = nn.ModuleList(
            [DecoderBlock(layers[i], layers[i + 1], layers[i + 1], norm=norm, act=act) for i in range(len(layers) - 1)])
        self.final_block = nn.ModuleList([conv_norm_act(layers[-1], out_channel, 1, norm=norm if (
                                                                                                         norm is not None) and norm.lower() != "instance" else None,
                                                        act=None) for out_channel in out_channels])

    def forward(self, x, skips):
        for layer, skip in zip(self.decoder, skips[::-1]):
            x = layer(x, skip)
        x = torch.cat([final_block(x) for final_block in self.final_block], dim=1)
        return x


class EdgeEnhanceRefiner(nn.Module):
    """Edge enhancement module supporting Sobel / DoG filtering."""

    def __init__(self, in_channels=1, noise_std=0.003, edge_mode='DoG'):
        super().__init__()
        self.noise_std = noise_std
        self.edge_mode = edge_mode

        if edge_mode == 'Sobel':
            sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
            sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
            self.sobel_x = nn.Conv2d(in_channels, in_channels, 3, 1, 1, bias=False, groups=in_channels)
            self.sobel_y = nn.Conv2d(in_channels, in_channels, 3, 1, 1, bias=False, groups=in_channels)
            self.sobel_x.weight.data = sobel_x.view(1, 1, 3, 3).repeat(in_channels, 1, 1, 1)
            self.sobel_y.weight.data = sobel_y.view(1, 1, 3, 3).repeat(in_channels, 1, 1, 1)
            self.sobel_x.weight.requires_grad = False
            self.sobel_y.weight.requires_grad = False

        elif edge_mode == 'DoG':
            self.gaussian1 = nn.Conv2d(in_channels, in_channels, 5, 1, 2, bias=False, groups=in_channels)
            self.gaussian2 = nn.Conv2d(in_channels, in_channels, 5, 1, 2, bias=False, groups=in_channels)
            self._init_gaussian(self.gaussian1, sigma=1.0)
            self._init_gaussian(self.gaussian2, sigma=2.0)
            self.gaussian1.weight.requires_grad = False
            self.gaussian2.weight.requires_grad = False

    def _init_gaussian(self, conv, sigma):
        """Initialise convolution weights with Gaussian kernel."""
        ksize = conv.kernel_size[0]
        ax = torch.arange(-ksize // 2 + 1., ksize // 2 + 1.)
        xx, yy = torch.meshgrid(ax, ax, indexing='ij')
        kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2. * sigma ** 2))
        kernel = kernel / kernel.sum()
        conv.weight.data = kernel.view(1, 1, ksize, ksize).repeat(conv.in_channels, 1, 1, 1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        if self.training:
            x = x + self.noise_std * torch.randn_like(x)

        if self.edge_mode == 'Sobel':
            gx = self.sobel_x(x)
            gy = self.sobel_y(x)
            edge = torch.sqrt(gx ** 2 + gy ** 2)
            x = x + 0.1 * edge
        elif self.edge_mode == 'DoG':
            blur1 = self.gaussian1(x)
            blur2 = self.gaussian2(x)
            edge = blur1 - blur2
            x = x + 0.1 * edge
        return x


class CellEmbed_Encoder(ImageEncoderViT):
    def __init__(
            self,
            extract_layers: List[int],
            img_size: int = 1024,
            patch_size: int = 16,
            in_chans: int = 3,
            embed_dim: int = 768,
            depth: int = 12,
            num_heads: int = 12,
            mlp_ratio: float = 4,
            out_chans: int = 256,
            qkv_bias: bool = True,
            norm_layer: Type[nn.Module] = nn.LayerNorm,
            act_layer: Type[nn.Module] = nn.GELU,
            use_abs_pos: bool = True,
            use_rel_pos: bool = False,
            rel_pos_zero_init: bool = True,
            window_size: int = 0,
            global_attn_indexes: Tuple[int, ...] = (),
    ) -> None:
        super().__init__(
            img_size,
            patch_size,
            in_chans,
            embed_dim,
            depth,
            num_heads,
            mlp_ratio,
            out_chans,
            qkv_bias,
            norm_layer,
            act_layer,
            use_abs_pos,
            use_rel_pos,
            rel_pos_zero_init,
            window_size,
            global_attn_indexes,
        )
        self.extract_layers = extract_layers
        self.ps = 8
        self.fine = EdgeEnhanceRefiner(in_channels=3, edge_mode="DoG")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        extracted_layers = []
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        scale_factor = self.patch_embed.proj.kernel_size[0] / self.ps
        if scale_factor != 1.0:
            x = self.fine(x)

        x = self.patch_embed(x)
        if self.pos_embed is not None:
            token_size1 = x.shape[1]
            token_size2 = x.shape[2]
            x = x + self.pos_embed[:, :token_size1, :token_size2, :]

        for depth, blk in enumerate(self.blocks):
            x = blk(x)
            if depth + 1 in self.extract_layers:
                extracted_layers.append(x)

        output = self.neck(extracted_layers[-1].permute(0, 3, 1, 2))
        _output = rearrange(output, "b c h w -> b c (h w)")
        return torch.mean(_output, axis=-1), extracted_layers[-1].permute(0, 3, 1, 2), extracted_layers


class CellEmbed_PromptEncoder(PromptEncoder):
    def __init__(
            self,
            embed_dim: int = 256,
            img_size: int = 1024,
            patch_size: int = 16,
            mask_in_chans: int = 16,
            activation: Type[nn.Module] = nn.GELU,
    ) -> None:
        image_embedding_size = (img_size // patch_size, img_size // patch_size)
        input_image_size = (img_size, img_size)
        super().__init__(
            embed_dim=embed_dim,
            image_embedding_size=image_embedding_size,
            input_image_size=input_image_size,
            mask_in_chans=mask_in_chans,
            activation=activation,
        )
        self.embed_dim = embed_dim
        self.img_size = img_size
        self.patch_size = patch_size


# ========== 提示辅助式注意力模块（控制附加强度） ==========
class PromptAuxAttention(nn.Module):
    """注意力仅控制提示的附加强度（0~0.2），确保提示仅为附加信息"""

    def __init__(self, channel_dim, reduction_ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel_dim, channel_dim // reduction_ratio),
            nn.ReLU(inplace=True),
            nn.Linear(channel_dim // reduction_ratio, channel_dim),
            nn.Tanh()
        )
        self.atten_scale = 0.2  # 最大附加强度20%

    def forward(self, prompt_emb):
        b, c, _, _ = prompt_emb.size()
        prompt_global = self.avg_pool(prompt_emb).view(b, c)
        aux_weight = self.fc(prompt_global).view(b, c, 1, 1)
        aux_weight = aux_weight * self.atten_scale  # 限制权重范围
        return aux_weight.expand_as(prompt_emb)


class CellViT_Instanseg(nn.Module):
    def __init__(
            self,
            num_nuclei_classes: int,
            num_tissue_classes: int,
            embed_dim: int,
            input_channels: int,
            depth: int,
            num_heads: int,
            extract_layers: List,
            mlp_ratio: float = 4,
            qkv_bias: bool = True,
            drop_rate: float = 0,
            attn_drop_rate: float = 0,
            drop_path_rate: float = 0,
            regression_loss: bool = False
    ):
        super().__init__()
        assert len(extract_layers) == 4, "Please provide 4 layers for skip connections"

        self.patch_size = 16
        self.num_tissue_classes = num_tissue_classes
        self.num_nuclei_classes = num_nuclei_classes
        self.embed_dim = embed_dim
        self.input_channels = input_channels
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.qkv_bias = qkv_bias
        self.extract_layers = extract_layers
        self.drop_rate = drop_rate
        self.attn_drop_rate = attn_drop_rate
        self.drop_path_rate = drop_path_rate

        # ViT encoder
        self.encoder = ViTCellViT(
            patch_size=self.patch_size,
            num_classes=self.num_tissue_classes,
            embed_dim=self.embed_dim,
            depth=self.depth,
            num_heads=self.num_heads,
            mlp_ratio=self.mlp_ratio,
            qkv_bias=self.qkv_bias,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            extract_layers=self.extract_layers,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
        )

        # Channel configuration for skip branches
        if self.embed_dim < 512:
            self.skip_dim_11 = 256
            self.skip_dim_12 = 128
            self.bottleneck_dim = 312
        else:
            self.skip_dim_11 = 512
            self.skip_dim_12 = 256
            self.bottleneck_dim = 512

        # Decoder branches
        self.decoder0 = nn.Sequential(
            Conv2DBlock(3, 32, 3, dropout=self.drop_rate),
            Conv2DBlock(32, 64, 3, dropout=self.drop_rate),
        )
        self.decoder1 = nn.Sequential(
            Deconv2DBlock(self.embed_dim, self.skip_dim_11, dropout=self.drop_rate),
            Deconv2DBlock(self.skip_dim_11, self.skip_dim_12, dropout=self.drop_rate),
            Deconv2DBlock(self.skip_dim_12, 128, dropout=self.drop_rate),
        )
        self.decoder2 = nn.Sequential(
            Deconv2DBlock(self.embed_dim, self.skip_dim_11, dropout=self.drop_rate),
            Deconv2DBlock(self.skip_dim_11, 256, dropout=self.drop_rate),
        )
        self.decoder3 = nn.Sequential(
            Deconv2DBlock(self.embed_dim, self.bottleneck_dim, dropout=self.drop_rate)
        )

        # Channel plan
        self.layers = [384, 312, 256, 128, 64]
        norm = "BATCH"
        act = "ReLu"
        out_channels = [[2], [2], [1]]
        self.decoders = nn.ModuleList(
            [Decoder(self.layers, out_channel, norm, act) for out_channel in out_channels]
        )

    def forward(self, x: torch.Tensor, retrieve_tokens: bool = False, prompts=None) -> dict:
        assert x.shape[-2] % self.patch_size == 0, "Input height must be divisible by patch_size"
        assert x.shape[-1] % self.patch_size == 0, "Input width must be divisible by patch_size"

        if retrieve_tokens:
            pass
        if prompts is not None:
            pass

        # Encoder forward pass
        classifier_logits, _, z = self.encoder(x)
        z0, z1, z2, z3, z4 = x, *z

        # Reshape tokens to feature maps
        patch_dim = [int(d / self.patch_size) for d in [x.shape[-2], x.shape[-1]]]
        z4 = z4[:, 1:, :].transpose(-1, -2).view(-1, self.embed_dim, *patch_dim).contiguous()
        z3 = z3[:, 1:, :].transpose(-1, -2).view(-1, self.embed_dim, *patch_dim).contiguous()
        z2 = z2[:, 1:, :].transpose(-1, -2).view(-1, self.embed_dim, *patch_dim).contiguous()
        z1 = z1[:, 1:, :].transpose(-1, -2).view(-1, self.embed_dim, *patch_dim).contiguous()

        # Decoder forward pass
        b3 = self.decoder3(z3.contiguous()).contiguous()
        b2 = self.decoder2(z2.contiguous()).contiguous()
        b1 = self.decoder1(z1.contiguous()).contiguous()
        b0 = self.decoder0(z0.contiguous()).contiguous()
        skips = [b0, b1, b2, b3]

        out_dict = torch.cat([decoder(z4, skips) for decoder in self.decoders], dim=1)
        return out_dict

    def calculate_instance_map(
            self, predictions: OrderedDict, magnification: Literal[20, 40] = 40
    ) -> Tuple[torch.Tensor, List[dict]]:
        predictions_ = predictions.copy()
        predictions_["nuclei_type_map"] = predictions_["nuclei_type_map"].permute(0, 2, 3, 1)
        predictions_["nuclei_binary_map"] = predictions_["nuclei_binary_map"].permute(0, 2, 3, 1)
        predictions_["hv_map"] = predictions_["hv_map"].permute(0, 2, 3, 1)

        cell_post_processor = DetectionCellPostProcessor(
            nr_types=self.num_nuclei_classes, magnification=magnification, gt=False
        )
        instance_preds = []
        type_preds = []

        for i in range(predictions_["nuclei_binary_map"].shape[0]):
            pred_map = np.concatenate(
                [
                    torch.argmax(predictions_["nuclei_type_map"], dim=-1)[i].detach().cpu()[..., None],
                    torch.argmax(predictions_["nuclei_binary_map"], dim=-1)[i].detach().cpu()[..., None],
                    predictions_["hv_map"][i].detach().cpu(),
                ],
                axis=-1,
            )
            instance_pred = cell_post_processor.post_process_cell_segmentation(pred_map)
            instance_preds.append(instance_pred[0])
            type_preds.append(instance_pred[1])

        return torch.Tensor(np.stack(instance_preds)), type_preds

    def generate_instance_nuclei_map(
            self, instance_maps: torch.Tensor, type_preds: List[dict]
    ) -> torch.Tensor:
        batch_size, h, w = instance_maps.shape
        instance_type_nuclei_maps = torch.zeros((batch_size, h, w, self.num_nuclei_classes))
        for i in range(batch_size):
            instance_type_nuclei_map = torch.zeros((h, w, self.num_nuclei_classes))
            instance_map = instance_maps[i]
            type_pred = type_preds[i]
            for nuclei, spec in type_pred.items():
                nuclei_type = spec["type"]
                instance_type_nuclei_map[:, :, nuclei_type][instance_map == nuclei] = nuclei
            instance_type_nuclei_maps[i, :, :, :] = instance_type_nuclei_map
        instance_type_nuclei_maps = instance_type_nuclei_maps.permute(0, 3, 1, 2)
        return torch.Tensor(instance_type_nuclei_maps)

    def freeze_encoder(self):
        for layer_name, p in self.encoder.named_parameters():
            if layer_name.split(".")[0] != "head":
                p.requires_grad = False

    def unfreeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = True


class Cellprompt_SAM(CellViT_Instanseg):
    """CellEmbed with SAM backbone + 分阶段提示策略（前20epoch禁用提示）"""

    def __init__(
            self,
            model_path: Union[Path, str],
            num_nuclei_classes: int,
            num_tissue_classes: int,
            vit_structure: Literal["SAM-B", "SAM-L", "SAM-H"],
            drop_rate: float = 0,
            regression_loss: bool = False,
            out_channels: list = [],
            layers: list = [],
            prompt_start_epoch: int = 20,  # 新增：提示启用的epoch阈值
            prompt_ramp_epochs: int = 5,  # 新增：提示权重线性提升的epoch数
    ):
        # Select backbone configuration
        if vit_structure.upper() == "SAM-B":
            self.init_vit_b()
        elif vit_structure.upper() == "SAM-L":
            self.init_vit_l()
        elif vit_structure.upper() == "SAM-H":
            self.init_vit_h()
        else:
            raise NotImplementedError("Unknown ViT-SAM backbone structure")

        self.input_channels = 3
        self.mlp_ratio = 4
        self.qkv_bias = True
        self.num_nuclei_classes = num_nuclei_classes
        self.model_path = model_path
        self.prompt_start_epoch = prompt_start_epoch  # 提示启用epoch
        self.prompt_ramp_epochs = prompt_ramp_epochs  # 权重提升周期

        # Base initialization
        super().__init__(
            num_nuclei_classes=num_nuclei_classes,
            num_tissue_classes=num_tissue_classes,
            embed_dim=self.embed_dim,
            input_channels=self.input_channels,
            depth=self.depth,
            num_heads=self.num_heads,
            extract_layers=self.extract_layers,
            mlp_ratio=self.mlp_ratio,
            qkv_bias=self.qkv_bias,
            drop_rate=drop_rate,
            attn_drop_rate=drop_rate,
            drop_path_rate=drop_rate,
            regression_loss=regression_loss,
        )

        # Replace encoder with SAM-style encoder
        self.prompt_embed_dim = 256
        self.encoder = CellEmbed_Encoder(
            extract_layers=self.extract_layers,
            depth=self.depth,
            embed_dim=self.embed_dim,
            mlp_ratio=4,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            num_heads=self.num_heads,
            qkv_bias=True,
            patch_size=16,
            use_rel_pos=True,
            global_attn_indexes=self.encoder_global_attn_indexes,
            window_size=14,
            out_chans=self.prompt_embed_dim,
        )

        self.patch_size = 16
        self.img_size = 1024

        # Prompt encoder
        self.prompt_encoder = PromptEncoder(
            embed_dim=self.prompt_embed_dim,
            image_embedding_size=(self.encoder.img_size // self.patch_size,
                                  self.encoder.img_size // self.patch_size),
            input_image_size=(self.encoder.img_size, self.encoder.img_size),
            mask_in_chans=16,
            activation=nn.GELU,
        )

        # Prompt auxiliary attention
        self.prompt_aux_atten = PromptAuxAttention(
            channel_dim=self.embed_dim,
            reduction_ratio=16
        )

        # Prompt embedding projection layer (trainable)
        self.prompt_emb_proj = nn.Conv2d(
            self.prompt_embed_dim,
            self.embed_dim,
            kernel_size=1,
            bias=True
        )

        # Disable windowed attention
        for blk in self.encoder.blocks:
            blk.window_size = 0

        # Decoder channel plan
        self.layers = [self.embed_dim, layers[2], layers[1], layers[0]]
        self.cnn_out1 = nn.Conv2d(self.embed_dim, self.layers[3], kernel_size=1)
        self.cnn_out2 = nn.Conv2d(self.embed_dim, self.layers[2], kernel_size=1)
        self.cnn_out3 = nn.Conv2d(self.embed_dim, self.layers[1], kernel_size=1)

        # Rebuild decoders
        norm = "BATCH"
        act = "ReLu"
        if isinstance(out_channels, int):
            out_channels = [[out_channels]]
        if isinstance(out_channels[0], int):
            out_channels = [out_channels]
        self.decoders = nn.ModuleList(
            [Decoder(self.layers, out_channel, norm, act) for out_channel in out_channels]
        )

        # Remove unused parent decoders
        del self.decoder0
        del self.decoder1
        del self.decoder2
        del self.decoder3

    def _get_prompt_weight(self, epoch: int) -> float:
        """
        计算当前epoch的提示权重（线性提升）
        - epoch < prompt_start_epoch: 权重=0（禁用提示）
        - prompt_start_epoch ≤ epoch < prompt_start_epoch+prompt_ramp_epochs: 权重线性提升到1
        - epoch ≥ prompt_start_epoch+prompt_ramp_epochs: 权重=1（满强度提示）
        """
        if epoch < self.prompt_start_epoch:
            return 0.0
        elif epoch < self.prompt_start_epoch + self.prompt_ramp_epochs:
            # 线性提升权重
            return (epoch - self.prompt_start_epoch) / self.prompt_ramp_epochs
        else:
            return 1.0

    def generate_auto_prompts(
            self,
            x: torch.Tensor,
            instanseg_model: object,
            num_bg_points: int = 10,
            bg_threshold: float = 0.1
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        from cellembed.utils.loss.cellprompt_loss import generate_prompt_points, format_prompt_for_sam

        device = x.device
        with torch.no_grad():
            raw_output = self.forward(x)

        fg_points, bg_points = generate_prompt_points(
            prediction=raw_output[0] if x.shape[0] == 1 else raw_output,
            instanseg_model=instanseg_model,
            num_bg_points=num_bg_points,
            bg_threshold=bg_threshold,
            peak_distance=7,
            seed_threshold=0.6,
            device=device
        )

        points_coords, points_labels = format_prompt_for_sam(
            foreground_points=fg_points,
            background_points=bg_points,
            img_size=(x.shape[-2], x.shape[-1]),
            device=device
        )
        return points_coords, points_labels

    def load_pretrained_encoder(self, model_path):
        state_dict = torch.load(str(model_path), map_location="cpu")
        image_encoder = self.encoder
        msg = image_encoder.load_state_dict(state_dict, strict=False)
        print(f"Loading checkpoint: {msg}")
        self.encoder = image_encoder

    def forward(self, x: torch.Tensor, retrieve_tokens: bool = False, prompts=None, epoch: int = 0):
        """
        新增epoch参数：控制提示是否启用及强度
        :param epoch: 当前训练的epoch数（由训练循环传入）
        """
        assert x.shape[-2] % self.patch_size == 0, "Image height must be divisible by patch_size"
        assert x.shape[-1] % self.patch_size == 0, "Image width must be divisible by patch_size"

        # Encoder forward pass
        classifier_logits, _, z = self.encoder(x)
        z0, z1, z2, z3, z4 = x, *z
        z4 = z4.permute(0, 3, 1, 2).contiguous()
        z3 = z3.permute(0, 3, 1, 2).contiguous()
        z2 = z2.permute(0, 3, 1, 2).contiguous()
        z1 = z1.permute(0, 3, 1, 2).contiguous()

        # ========== 分阶段提示逻辑 ==========
        prompt_emb = None
        batch_size = x.shape[0]
        # 1. 获取当前epoch的提示权重
        prompt_weight = self._get_prompt_weight(epoch)

        # 2. 权重为0时，直接跳过提示处理（完全禁用）
        if prompt_weight > 0 and prompts is not None:
            batch_prompt_embs = []
            if not isinstance(prompts, list):
                prompts = [prompts] * batch_size
            prompts = prompts[:batch_size] if len(prompts) > batch_size else prompts + [{}] * (
                    batch_size - len(prompts))

            for idx, prompt in enumerate(prompts):
                if not prompt or "points" not in prompt:
                    empty_emb = torch.zeros(1, self.prompt_embed_dim, z4.shape[2], z4.shape[3], device=x.device)
                    batch_prompt_embs.append(empty_emb)
                    continue

                # 提取并校验points
                points_coords, points_labels = prompt["points"]
                if isinstance(points_coords, tuple):
                    points_coords = torch.cat([p for p in points_coords if isinstance(p, torch.Tensor)], dim=0) if len(
                        points_coords) > 0 else torch.empty((1, 0, 2), device=x.device)
                if isinstance(points_labels, tuple):
                    points_labels = torch.cat([p for p in points_labels if isinstance(p, torch.Tensor)], dim=0) if len(
                        points_labels) > 0 else torch.empty((1, 0), device=x.device)
                if points_coords.dim() != 3:
                    points_coords = points_coords.view(1, -1, 2)
                if points_labels.dim() != 2:
                    points_labels = points_labels.view(1, -1)

                # 生成提示嵌入
                try:
                    single_prompt_emb = self.prompt_encoder(
                        points=(points_coords, points_labels),
                        boxes=None,
                        masks=None
                    )
                    if not isinstance(single_prompt_emb, torch.Tensor):
                        single_prompt_emb = torch.zeros(1, self.prompt_embed_dim, z4.shape[2], z4.shape[3],
                                                        device=x.device)
                except:
                    single_prompt_emb = torch.zeros(1, self.prompt_embed_dim, z4.shape[2], z4.shape[3], device=x.device)

                batch_prompt_embs.append(single_prompt_emb)

            # 合并提示嵌入并融合
            batch_prompt_embs = [emb for emb in batch_prompt_embs if isinstance(emb, torch.Tensor)]
            if len(batch_prompt_embs) > 0:
                prompt_emb = torch.cat(batch_prompt_embs, dim=0)
                prompt_emb = self.prompt_emb_proj(prompt_emb)
                prompt_emb = F.interpolate(
                    prompt_emb,
                    size=(z4.shape[2], z4.shape[3]),
                    mode='bilinear',
                    align_corners=False
                )

                # 计算注意力权重并应用当前epoch的提示权重
                aux_weight = self.prompt_aux_atten(prompt_emb) * prompt_weight
                # 提示仅做附加修正（z4绝对主导）
                z4 = z4 + z4 * aux_weight * prompt_emb

        # Decoder forward pass
        b1 = self.cnn_out1(F.interpolate(z1, scale_factor=8, mode='bilinear', align_corners=False))
        b2 = self.cnn_out2(F.interpolate(z2, scale_factor=4, mode='bilinear', align_corners=False))
        b3 = self.cnn_out3(F.interpolate(z3, scale_factor=2, mode='bilinear', align_corners=False))
        skips = [b1, b2, b3]

        out_dict = torch.cat([decoder(z4, skips) for decoder in self.decoders], dim=1)
        return out_dict

    def init_vit_b(self):
        self.embed_dim = 768
        self.depth = 12
        self.num_heads = 12
        self.interaction_indexes = [[0, 2], [3, 5], [6, 8], [9, 11]]
        self.encoder_global_attn_indexes = [2, 5, 8, 11]
        self.extract_layers = [3, 6, 9, 12]

    def init_vit_l(self):
        self.embed_dim = 1024
        self.depth = 24
        self.num_heads = 16
        self.interaction_indexes = [[0, 5], [6, 11], [12, 17], [18, 23]]
        self.encoder_global_attn_indexes = [5, 11, 17, 23]
        self.extract_layers = [6, 12, 18, 24]

    def init_vit_h(self):
        self.embed_dim = 1280
        self.depth = 32
        self.num_heads = 16
        self.interaction_indexes = [[0, 7], [8, 15], [16, 23], [24, 31]]
        self.encoder_global_attn_indexes = [7, 15, 23, 31]
        self.extract_layers = [8, 16, 24, 32]