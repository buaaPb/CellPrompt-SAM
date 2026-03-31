def get_crop_probs(x: torch.Tensor,
                   c: torch.Tensor,
                   sigma: torch.Tensor,
                   centroids_idx: torch.Tensor,
                   feature_engineering,
                   object_classifier,
                   window_size: int = 128):
    h, w = x.shape[-2:]
    C = c.shape[0]

    mesh_grid_flat, window_slices = centre_crop(centroids_idx, window_size, h, w)
    x = feature_engineering(x, c, sigma, window_size // 2, mesh_grid_flat).reshape(C, -1, window_size, window_size)

    x = object_classifier(x)  # C,1

    return x


class SimpleCNN(nn.Module):
    def __init__(self, input_channels, output_size=1):
        super(SimpleCNN, self).__init__()
        # First convolutional layer
        self.conv1 = nn.Conv2d(in_channels=input_channels, out_channels=16, kernel_size=3, padding=1)
        # Second convolutional layer
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        # Adaptive average pooling to ensure fixed-size output
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        # Fully connected layer
        self.fc1 = nn.Linear(in_features=32, out_features=output_size)

    def forward(self, x):
        # Apply first convolution, then ReLU activation, and pooling
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, kernel_size=2)
        # Apply second convolution, then ReLU activation, and pooling
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, kernel_size=2)
        # Apply adaptive pooling to get a fixed-size output
        x = self.adaptive_pool(x)
        # Remove extra dimensions
        x = x.view(x.size(0), -1)
        # Apply the fully connected layer
        x = self.fc1(x)
        return x

class MedianFilter(nn.Module):
    def __init__(self, kernel_size: Tuple[int, int]):
        from kornia.filters import MedianBlur
        super(MedianFilter, self).__init__()
        self.kernel_size = kernel_size
        self.MedianBlur = MedianBlur(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.MedianBlur(x)


from einops import rearrange

if self.use_object_classifier:
    model.object_classifier = SimpleCNN(MLP_input_dim, output_size=1)
    self.object_classifier = model.object_classifier.to(self.device)


    class CellViT_Instanseg(nn.Module):
        def __init__(
                self,
                num_nuclei_classes: int,  # Number of nucleus classes (including background)
                num_tissue_classes: int,  # Number of tissue classes
                embed_dim: int,  # ViT embedding dimension (token feature size)
                input_channels: int,  # Number of input image channels
                depth: int,  # Number of Transformer blocks in ViT
                num_heads: int,  # Number of attention heads in ViT
                extract_layers: List,  # Transformer block indices used for skip connections
                mlp_ratio: float = 4,  # Hidden dimension ratio in MLP block
                qkv_bias: bool = True,  # Whether to use bias in Q/K/V projections
                drop_rate: float = 0,  # Dropout rate in MLP
                attn_drop_rate: float = 0,  # Dropout rate in attention
                drop_path_rate: float = 0,  # Stochastic depth rate (DropPath)
                regression_loss: bool = False  # Whether to use regression loss
        ):
            # For simplicity, we assume exactly 4 layers are used for skip connections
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
                patch_size=self.patch_size,  # Patch size for tokenization
                num_classes=self.num_tissue_classes,  # Number of tissue classes
                embed_dim=self.embed_dim,  # ViT embedding dimension
                depth=self.depth,  # Number of Transformer layers
                num_heads=self.num_heads,  # Number of attention heads
                mlp_ratio=self.mlp_ratio,  # MLP hidden size ratio
                qkv_bias=self.qkv_bias,  # Use bias in Q/K/V
                norm_layer=partial(nn.LayerNorm, eps=1e-6),  # Normalization layer
                extract_layers=self.extract_layers,  # Layers to extract for skip connections
                drop_rate=drop_rate,
                attn_drop_rate=attn_drop_rate,
                drop_path_rate=drop_path_rate,
            )

            # Channel configuration for skip branches depending on encoder width
            if self.embed_dim < 512:
                self.skip_dim_11 = 256
                self.skip_dim_12 = 128
                self.bottleneck_dim = 312
            else:
                self.skip_dim_11 = 512
                self.skip_dim_12 = 256
                self.bottleneck_dim = 512

            # Version with shared skip connections
            self.decoder0 = nn.Sequential(
                Conv2DBlock(3, 32, 3, dropout=self.drop_rate),
                Conv2DBlock(32, 64, 3, dropout=self.drop_rate),
            )  # Skip after positional encoding; expected spatial shape H x W with 64 channels

            self.decoder1 = nn.Sequential(
                Deconv2DBlock(self.embed_dim, self.skip_dim_11, dropout=self.drop_rate),
                Deconv2DBlock(self.skip_dim_11, self.skip_dim_12, dropout=self.drop_rate),
                Deconv2DBlock(self.skip_dim_12, 128, dropout=self.drop_rate),
            )  # Skip connection 1

            self.decoder2 = nn.Sequential(
                Deconv2DBlock(self.embed_dim, self.skip_dim_11, dropout=self.drop_rate),
                Deconv2DBlock(self.skip_dim_11, 256, dropout=self.drop_rate),
            )  # Skip connection 2

            self.decoder3 = nn.Sequential(
                Deconv2DBlock(self.embed_dim, self.bottleneck_dim, dropout=self.drop_rate)
            )  # Skip connection 3

            # Channel plan across decoder stages (from deep to shallow)
            self.layers = [384, 312, 256, 128, 64]

            norm = "BATCH"
            act = "ReLu"
            # Three prediction heads concatenated along channel dim (e.g., [2], [2], [1])
            out_channels = [[2], [2], [1]]
            self.decoders = nn.ModuleList(
                [Decoder(self.layers, out_channel, norm, act) for out_channel in out_channels]
            )

        def forward(self, x: torch.Tensor, retrieve_tokens: bool = False) -> dict:
            # Ensure spatial dimensions are divisible by the patch size
            assert x.shape[-2] % self.patch_size == 0, "Input height must be divisible by patch_size"
            assert x.shape[-1] % self.patch_size == 0, "Input width must be divisible by patch_size"

            # Encoder forward pass
            classifier_logits, _, z = self.encoder(x)

            # Unpack skip tokens (z1..z4) together with raw input (z0)
            z0, z1, z2, z3, z4 = x, *z

            # Reshape tokens back to feature maps for convolutional decoding (restore spatial dims)
            patch_dim = [int(d / self.patch_size) for d in [x.shape[-2], x.shape[-1]]]
            z4 = z4[:, 1:, :].transpose(-1, -2).view(-1, self.embed_dim, *patch_dim).contiguous()
            z3 = z3[:, 1:, :].transpose(-1, -2).view(-1, self.embed_dim, *patch_dim).contiguous()
            z2 = z2[:, 1:, :].transpose(-1, -2).view(-1, self.embed_dim, *patch_dim).contiguous()
            z1 = z1[:, 1:, :].transpose(-1, -2).view(-1, self.embed_dim, *patch_dim).contiguous()

            # Multi-scale decoder branches
            b3 = self.decoder3(z3.contiguous()).contiguous()  # B x 312 x 32 x 32
            b2 = self.decoder2(z2.contiguous()).contiguous()  # B x 256 x 64 x 64
            b1 = self.decoder1(z1.contiguous()).contiguous()  # B x 128 x 128 x 128
            b0 = self.decoder0(z0.contiguous()).contiguous()  # B x 64  x 256 x 256

            # Assemble skip list from shallow to deep
            skips = [b0, b1, b2, b3]

            # Run all task decoders and concatenate their outputs along channel dimension
            out_dict = torch.cat([decoder(z4, skips) for decoder in self.decoders], dim=1)
            return out_dict