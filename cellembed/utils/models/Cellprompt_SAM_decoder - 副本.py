from collections import OrderedDict
from einops import rearrange
from functools import partial
from pathlib import Path
from typing import List, Literal, Tuple, Union, Type

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_dilation
from skimage import measure

from cellembed.utils.models.SAM.utils import ViTCellViT
from cellembed.utils.models.SAM.image_encoder import ImageEncoderViT
from cellembed.utils.models.SAM.post_proc_cellvit import DetectionCellPostProcessor
from cellembed.utils.models.SAM.prompt_encoder import PromptEncoder
from cellembed.utils.models.SAM.mask_decoder import MaskDecoder

from cellembed.utils.models.SAM.common import MLPBlock
from cellembed.utils.models.SAM.transformer import TwoWayAttentionBlock

class TwoWayTransformer(nn.Module):
    def __init__(
        self,
        depth: int,
        embedding_dim: int,
        num_heads: int,
        mlp_dim: int,
        activation: Type[nn.Module] = nn.ReLU,
        attention_downsample_rate: int = 2,
    ) -> None:
        super().__init__()
        self.depth = depth
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.layers = nn.ModuleList()

        for i in range(depth):
            self.layers.append(
                TwoWayAttentionBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    activation=activation,
                    attention_downsample_rate=attention_downsample_rate,
                    skip_first_layer_pe=(i == 0),
                )
            )

        self.final_attn_token_to_image = nn.MultiheadAttention(
            embedding_dim, num_heads, batch_first=True
        )
        self.norm_final_attn = nn.LayerNorm(embedding_dim)

        # 核心修复：初始化位置编码投影层（1024→256）
        self.pe_proj = nn.Linear(1024, embedding_dim) if embedding_dim != 1024 else nn.Identity()

    def forward(
        self,
        image_embedding: torch.Tensor,
        image_pe: torch.Tensor,
        point_embedding: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 展平图像特征和位置编码
        bs, c, h, w = image_embedding.shape
        image_embedding = image_embedding.flatten(2).permute(0, 2, 1)  # (B, H*W, 256)
        image_pe = image_pe.flatten(2).permute(0, 2, 1)                # (B, H*W, 1024)

        # 核心修复：投影位置编码到256维
        image_pe = self.pe_proj(image_pe)  # (B, H*W, 1024) → (B, H*W, 256)

        # 初始化查询（点提示）和键值（图像）
        queries = point_embedding
        keys = image_embedding

        # Transformer前向传播
        for layer in self.layers:
            queries, keys = layer(
                queries=queries,
                keys=keys,
                query_pe=point_embedding,
                key_pe=image_pe,  # 维度已匹配
            )

        # 最后一次注意力层
        q = queries + point_embedding
        k = keys + image_pe
        attn_out = self.final_attn_token_to_image(
            query=q, key=k, value=keys
        )[0]
        queries = queries + attn_out
        queries = self.norm_final_attn(queries)

        # 恢复图像特征形状
        keys = keys.permute(0, 2, 1).view(bs, c, h, w)

        return queries, keys

# 保留原文件中其他基础类（无修改，此处仅占位，实际保留你原有代码）
class Conv2DBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, dropout: float = 0) -> None:
        super().__init__()
        norm = "BATCH"
        act = "ReLU"
        self.conv0 = self._conv_norm_act(in_channels, out_channels, 1, norm, act)
        self.conv1 = self._conv_norm_act(in_channels, out_channels, kernel_size, norm, act)
        self.conv2 = self._conv_norm_act(out_channels, out_channels, kernel_size, norm, act)
        self.conv3 = self._conv_norm_act(out_channels, out_channels, kernel_size, norm, act)
        self.conv4 = self._conv_norm_act(out_channels, out_channels, kernel_size, norm, act)

    def _conv_norm_act(self, in_ch, out_ch, sz, norm, act):
        norm_layer = nn.BatchNorm2d(out_ch) if norm.lower() == "batch" else nn.Identity()
        act_layer = nn.ReLU(inplace=True) if act.lower() == "relu" else nn.Identity()
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, sz, padding=sz//2),
            norm_layer,
            act_layer
        )

    def forward(self, x):
        proj = self.conv0(x)
        x = self.conv1(x)
        x = proj + self.conv2(x)
        x = x + self.conv4(self.conv3(x))
        return x

class Deconv2DBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, dropout: float = 0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2, padding=0, output_padding=0),
            nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=(kernel_size-1)//2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.block(x)

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, norm="BATCH", act="ReLU", shallow=False):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.conv0 = self._conv_norm_act(out_channels, out_channels, 3, norm, act)
        self.conv_skip = self._conv_norm_act(skip_channels, out_channels, 1, norm, act)
        self.conv1 = self._conv_norm_act(out_channels, out_channels, 3, norm, act)
        self.conv2 = self._conv_norm_act(out_channels, out_channels, 3, norm, act)
        self.conv3 = self._conv_norm_act(out_channels, out_channels, 3, norm, act) if not shallow else nn.Identity()
        self.conv4 = self._conv_norm_act(out_channels, out_channels, 3, norm, act)

    def _conv_norm_act(self, in_ch, out_ch, sz, norm, act):
        norm_layer = nn.BatchNorm2d(out_ch) if norm.lower() == "batch" else nn.Identity()
        act_layer = nn.ReLU(inplace=True) if act.lower() == "relu" else nn.Identity()
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, sz, padding=sz//2),
            norm_layer,
            act_layer
        )

    def forward(self, x, skip=None):
        x = self.conv_transpose(x)
        proj = self.conv0(x)
        x = self.conv1(x)
        x = proj + self.conv2(x + self.conv_skip(skip))
        x = x + self.conv4(self.conv3(x))
        return x

class Decoder(nn.Module):
    def __init__(self, layers, out_channels, norm, act):
        super().__init__()
        out_channels = [[c] if isinstance(c, int) else c for c in out_channels] if isinstance(out_channels, (list, tuple)) else [[out_channels]]
        self.decoder = nn.ModuleList([DecoderBlock(layers[i], layers[i+1], layers[i+1], norm, act) for i in range(len(layers)-1)])
        self.final_block = nn.ModuleList([self._conv_norm_act(layers[-1], oc[0], 1, norm, None) for oc in out_channels])

    def _conv_norm_act(self, in_ch, out_ch, sz, norm, act):
        norm_layer = nn.BatchNorm2d(out_ch) if (norm and norm.lower() != "instance") else nn.Identity()
        act_layer = nn.Identity() if act is None else (nn.ReLU(inplace=True) if act.lower() == "relu" else nn.Identity())
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, sz, padding=sz//2),
            norm_layer,
            act_layer
        )

    def forward(self, x, skips):
        for layer, skip in zip(self.decoder, skips[::-1]):
            x = layer(x, skip)
        x = torch.cat([fb(x) for fb in self.final_block], dim=1)
        return x

class EdgeEnhanceRefiner(nn.Module):
    def __init__(self, in_channels=1, noise_std=0.003, edge_mode='DoG'):
        super().__init__()
        self.noise_std = noise_std
        self.edge_mode = edge_mode

        if edge_mode == 'Sobel':
            sobel_x = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32)
            sobel_y = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32)
            self.sobel_x = nn.Conv2d(in_channels, in_channels, 3, 1, 1, bias=False, groups=in_channels)
            self.sobel_y = nn.Conv2d(in_channels, in_channels, 3, 1, 1, bias=False, groups=in_channels)
            self.sobel_x.weight.data = sobel_x.view(1,1,3,3).repeat(in_channels,1,1,1)
            self.sobel_y.weight.data = sobel_y.view(1,1,3,3).repeat(in_channels,1,1,1)
            self.sobel_x.weight.requires_grad = False
            self.sobel_y.weight.requires_grad = False

        elif edge_mode == 'DoG':
            self.gaussian1 = nn.Conv2d(in_channels, in_channels, 5, 1, 2, bias=False, groups=in_channels)
            self.gaussian2 = nn.Conv2d(in_channels, in_channels, 5, 1, 2, bias=False, groups=in_channels)
            self._init_gaussian(self.gaussian1, 1.0)
            self._init_gaussian(self.gaussian2, 2.0)
            self.gaussian1.weight.requires_grad = False
            self.gaussian2.weight.requires_grad = False

    def _init_gaussian(self, conv, sigma):
        ksize = conv.kernel_size[0]
        ax = torch.arange(-ksize//2 + 1., ksize//2 + 1.)
        xx, yy = torch.meshgrid(ax, ax, indexing='ij')
        kernel = torch.exp(-(xx**2 + yy**2)/(2.*sigma**2))
        kernel = kernel / kernel.sum()
        conv.weight.data = kernel.view(1,1,ksize,ksize).repeat(conv.in_channels,1,1,1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        if self.training:
            x = x + self.noise_std * torch.randn_like(x)
        if self.edge_mode == 'Sobel':
            gx = self.sobel_x(x)
            gy = self.sobel_y(x)
            edge = torch.sqrt(gx**2 + gy**2)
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
            img_size, patch_size, in_chans, embed_dim, depth, num_heads,
            mlp_ratio, out_chans, qkv_bias, norm_layer, act_layer,
            use_abs_pos, use_rel_pos, rel_pos_zero_init, window_size, global_attn_indexes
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
        assert len(extract_layers) == 4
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

        self.encoder = ViTCellViT(
            patch_size=self.patch_size, num_classes=self.num_tissue_classes,
            embed_dim=self.embed_dim, depth=self.depth, num_heads=self.num_heads,
            mlp_ratio=self.mlp_ratio, qkv_bias=self.qkv_bias,
            norm_layer=partial(nn.LayerNorm, eps=1e-6), extract_layers=self.extract_layers,
            drop_rate=drop_rate, attn_drop_rate=attn_drop_rate, drop_path_rate=drop_path_rate
        )

        if self.embed_dim < 512:
            self.skip_dim_11 = 256
            self.skip_dim_12 = 128
            self.bottleneck_dim = 312
        else:
            self.skip_dim_11 = 512
            self.skip_dim_12 = 256
            self.bottleneck_dim = 512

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

        self.layers = [384, 312, 256, 128, 64]
        norm = "BATCH"
        act = "ReLu"
        out_channels = [[2], [2], [1]]
        self.decoders = nn.ModuleList([Decoder(self.layers, oc, norm, act) for oc in out_channels])

    def forward(self, x: torch.Tensor, retrieve_tokens: bool = False, prompts=None) -> dict:
        assert x.shape[-2] % self.patch_size == 0 and x.shape[-1] % self.patch_size == 0
        classifier_logits, _, z = self.encoder(x)
        z0, z1, z2, z3, z4 = x, *z
        patch_dim = [int(d/self.patch_size) for d in [x.shape[-2], x.shape[-1]]]
        z4 = z4[:,1:,:].transpose(-1,-2).view(-1, self.embed_dim, *patch_dim).contiguous()
        z3 = z3[:,1:,:].transpose(-1,-2).view(-1, self.embed_dim, *patch_dim).contiguous()
        z2 = z2[:,1:,:].transpose(-1,-2).view(-1, self.embed_dim, *patch_dim).contiguous()
        z1 = z1[:,1:,:].transpose(-1,-2).view(-1, self.embed_dim, *patch_dim).contiguous()

        b3 = self.decoder3(z3.contiguous()).contiguous()
        b2 = self.decoder2(z2.contiguous()).contiguous()
        b1 = self.decoder1(z1.contiguous()).contiguous()
        b0 = self.decoder0(z0.contiguous()).contiguous()
        skips = [b0, b1, b2, b3]
        out_dict = torch.cat([decoder(z4, skips) for decoder in self.decoders], dim=1)
        return out_dict

    def calculate_instance_map(self, predictions: OrderedDict, magnification: Literal[20,40] = 40) -> Tuple[torch.Tensor, List[dict]]:
        predictions_ = predictions.copy()
        predictions_["nuclei_type_map"] = predictions_["nuclei_type_map"].permute(0,2,3,1)
        predictions_["nuclei_binary_map"] = predictions_["nuclei_binary_map"].permute(0,2,3,1)
        predictions_["hv_map"] = predictions_["hv_map"].permute(0,2,3,1)
        cell_post_processor = DetectionCellPostProcessor(nr_types=self.num_nuclei_classes, magnification=magnification, gt=False)
        instance_preds = []
        type_preds = []
        for i in range(predictions_["nuclei_binary_map"].shape[0]):
            pred_map = np.concatenate([
                torch.argmax(predictions_["nuclei_type_map"], dim=-1)[i].detach().cpu()[...,None],
                torch.argmax(predictions_["nuclei_binary_map"], dim=-1)[i].detach().cpu()[...,None],
                predictions_["hv_map"][i].detach().cpu()
            ], axis=-1)
            instance_pred = cell_post_processor.post_process_cell_segmentation(pred_map)
            instance_preds.append(instance_pred[0])
            type_preds.append(instance_pred[1])
        return torch.Tensor(np.stack(instance_preds)), type_preds

    def generate_instance_nuclei_map(self, instance_maps: torch.Tensor, type_preds: List[dict]) -> torch.Tensor:
        batch_size, h, w = instance_maps.shape
        instance_type_nuclei_maps = torch.zeros((batch_size, h, w, self.num_nuclei_classes))
        for i in range(batch_size):
            instance_type_nuclei_map = torch.zeros((h, w, self.num_nuclei_classes))
            instance_map = instance_maps[i]
            type_pred = type_preds[i]
            for nuclei, spec in type_pred.items():
                nuclei_type = spec["type"]
                instance_type_nuclei_map[:, :, nuclei_type][instance_map == nuclei] = nuclei
            instance_type_nuclei_maps[i] = instance_type_nuclei_map
        return instance_type_nuclei_maps.permute(0,3,1,2)

    def freeze_encoder(self):
        for layer_name, p in self.encoder.named_parameters():
            if layer_name.split(".")[0] != "head":
                p.requires_grad = False

    def unfreeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = True

# ========== 核心修改的 Cellprompt_SAM 类 ==========
class Cellprompt_SAM(CellViT_Instanseg):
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
    ):
        # 初始化ViT结构参数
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

        # 父类初始化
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

        # 替换编码器为SAM风格编码器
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
        self.mask_threshold = 0.53

        # 初始化提示编码器
        self.prompt_encoder = PromptEncoder(
            embed_dim=self.prompt_embed_dim,
            image_embedding_size=(self.encoder.img_size // self.patch_size, self.encoder.img_size // self.patch_size),
            input_image_size=(self.encoder.img_size, self.encoder.img_size),
            mask_in_chans=16,
            activation=nn.GELU,
        )

        # ========== 关键：使用重写的 TwoWayTransformer ==========
        self.transformer = TwoWayTransformer(
            depth=2,
            embedding_dim=self.prompt_embed_dim,
            num_heads=8,
            mlp_dim=2048,
            activation=nn.GELU
        )

        # ========== 关键：传入重写的 Transformer 到 MaskDecoder ==========
        self.mask_decoder = MaskDecoder(
            transformer_dim=self.prompt_embed_dim,
            transformer=self.transformer,
            num_multimask_outputs=3,
            activation=nn.GELU,
        )

        # 提示嵌入投影层
        self.prompt_emb_proj = nn.Conv2d(
            self.prompt_embed_dim,
            self.embed_dim,
            kernel_size=1,
            bias=True
        )

        # 禁用窗口注意力
        for blk in self.encoder.blocks:
            blk.window_size = 0

        # 解码器通道配置
        self.layers = [self.embed_dim, layers[2], layers[1], layers[0]]
        self.cnn_out1 = nn.Conv2d(self.embed_dim, self.layers[3], kernel_size=1)
        self.cnn_out2 = nn.Conv2d(self.embed_dim, self.layers[2], kernel_size=1)
        self.cnn_out3 = nn.Conv2d(self.embed_dim, self.layers[1], kernel_size=1)

        # 解码器初始化
        norm = "BATCH"
        act = "ReLu"
        if isinstance(out_channels, int):
            out_channels = [[out_channels]]
        if isinstance(out_channels[0], int):
            out_channels = [out_channels]
        self.decoders = nn.ModuleList([Decoder(self.layers, oc, norm, act) for oc in out_channels])

        # 删除无用解码器
        del self.decoder0
        del self.decoder1
        del self.decoder2
        del self.decoder3

    def load_pretrained_encoder(self, model_path):
        state_dict = torch.load(str(model_path), map_location="cpu")
        image_encoder = self.encoder
        msg = image_encoder.load_state_dict(state_dict, strict=False)
        print(f"Loading checkpoint: {msg}")
        self.encoder = image_encoder

    def _generate_fine_grained_prompts(self, cell_prob: torch.Tensor) -> list:
        device = cell_prob.device
        B, _, H, W = cell_prob.shape
        prompts = []
        for b in range(B):
            prob_np = cell_prob[b,0].detach().cpu().numpy()
            binary_mask = (prob_np > self.mask_threshold).astype(np.uint8)
            mask_prompt = torch.tensor(binary_mask, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
            mask_prompt = F.interpolate(
                mask_prompt,
                size=(H//self.patch_size, W//self.patch_size),
                mode='bilinear',
                align_corners=False
            )
            prompts.append({"masks": mask_prompt})
        return prompts

    def forward(self, x: torch.Tensor, retrieve_tokens: bool = False, prompts=None):
        # 输入尺寸校验
        assert x.shape[-2] % self.patch_size == 0 and x.shape[-1] % self.patch_size == 0

        # 编码器前向
        classifier_logits, _, z = self.encoder(x)
        z0, z1, z2, z3, z4 = x, *z
        z4 = z4.permute(0,3,1,2).contiguous()
        z3 = z3.permute(0,3,1,2).contiguous()
        z2 = z2.permute(0,3,1,2).contiguous()
        z1 = z1.permute(0,3,1,2).contiguous()

        # 掩码提示处理
        prompt_emb = None
        batch_size = x.shape[0]
        if prompts is not None and len(prompts) > 0:
            batch_prompt_embs = []
            prompts = prompts[:batch_size] if len(prompts) > batch_size else prompts + [{}]*(batch_size - len(prompts))
            for idx, prompt in enumerate(prompts):
                if not prompt or "masks" not in prompt:
                    empty_emb = torch.zeros(1, self.prompt_embed_dim, z4.shape[2], z4.shape[3], device=x.device)
                    batch_prompt_embs.append(empty_emb)
                    continue
                masks = prompt["masks"]
                if masks.dim() != 4:
                    masks = masks.unsqueeze(0) if masks.dim() == 3 else masks
                    masks = masks.unsqueeze(0) if masks.dim() == 2 else masks
                masks = F.interpolate(masks, size=(z4.shape[2], z4.shape[3]), mode='bilinear', align_corners=False)
                try:
                    single_prompt_emb = self.prompt_encoder(
                        points=(torch.empty((1,0,2), device=x.device), torch.empty((1,0), device=x.device)),
                        boxes=None,
                        masks=masks
                    )
                    if not isinstance(single_prompt_emb, torch.Tensor):
                        single_prompt_emb = torch.zeros(1, self.prompt_embed_dim, z4.shape[2], z4.shape[3], device=x.device)
                except:
                    single_prompt_emb = torch.zeros(1, self.prompt_embed_dim, z4.shape[2], z4.shape[3], device=x.device)
                batch_prompt_embs.append(single_prompt_emb)
            if len(batch_prompt_embs) > 0:
                prompt_emb = torch.cat(batch_prompt_embs, dim=0)
                prompt_emb = self.prompt_emb_proj(prompt_emb)
                prompt_emb = F.interpolate(prompt_emb, size=(z4.shape[2], z4.shape[3]), mode='bilinear', align_corners=False)
                z4 = z4 + prompt_emb

        # 解码器前向
        b1 = self.cnn_out1(F.interpolate(z1, scale_factor=8, mode='bilinear', align_corners=False))
        b2 = self.cnn_out2(F.interpolate(z2, scale_factor=4, mode='bilinear', align_corners=False))
        b3 = self.cnn_out3(F.interpolate(z3, scale_factor=2, mode='bilinear', align_corners=False))
        skips = [b1, b2, b3]
        out_dict = torch.cat([decoder(z4, skips) for decoder in self.decoders], dim=1)

        if retrieve_tokens:
            return out_dict, (z0, z1, z2, z3, z4)
        return out_dict

    def init_vit_b(self):
        self.embed_dim = 768
        self.depth = 12
        self.num_heads = 12
        self.interaction_indexes = [[0,2],[3,5],[6,8],[9,11]]
        self.encoder_global_attn_indexes = [2,5,8,11]
        self.extract_layers = [3,6,9,12]

    def init_vit_l(self):
        self.embed_dim = 1024
        self.depth = 24
        self.num_heads = 16
        self.interaction_indexes = [[0,5],[6,11],[12,17],[18,23]]
        self.encoder_global_attn_indexes = [5,11,17,23]
        self.extract_layers = [6,12,18,24]

    def init_vit_h(self):
        self.embed_dim = 1280
        self.depth = 32
        self.num_heads = 16
        self.interaction_indexes = [[0,7],[8,15],[16,23],[24,31]]
        self.encoder_global_attn_indexes = [7,15,23,31]
        self.extract_layers = [8,16,24,32]