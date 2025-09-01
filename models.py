from torch import nn
import torch
import torch.nn.functional as F
from typing import List, Optional, Callable, Union, Any
from modules import (
    ResidualBlock,
    UpsampleBlock,
    DownsampleBlock,
    AttentionBlock,
    nonlinearity,
    normalize
)
from dataclasses import dataclass
from transformers import AutoModel
import math


@dataclass
class UNetConfig:
    in_channels: int = 3
    out_channels: int = 3
    base_channels: int = 32
    channel_multipliers: List[int] = None
    attention_resolutions: List[int] = None
    block_depth: int = 2
    activation: str = 'SiLU'
    use_attention: bool = True
    use_conv_in_downsample: bool = True
    use_conv_in_upsample: bool = True
    dropout: float = 0.3
    input_resolution: int = 224
    cond_input_dim: Optional[int] = 2
    cond_embd_dim: Optional[int] = 128
    
    def __post_init__(self):
        if self.channel_multipliers is None:
            self.channel_multipliers = [2, 2, 4, 4, 8]
        if self.attention_resolutions is None:
            self.attention_resolutions = [28, 14, 7] 


@dataclass
class MainConfig:
    num_slices: int = 64
    base_model_id: str = "facebook/convnextv2-base-22k-224"
    trust_remote_code: bool = True
    num_labels: int = 2
    head_type: str = "mlp"   
    head_activation: Union[str, Callable[[torch.Tensor], torch.Tensor]] = "gelu"
    head_dropout: float = 0.2
    head_hidden_sizes: List[int] = None
    pooling: str = "cls"
    freeze_base: bool = True
    feature_dim: Optional[int] = None
    
    def __post_init__(self):
        if self.head_hidden_sizes is None:
            self.head_hidden_sizes = [512, 256]
    

def _get_activation(act: Union[str, Callable]):
    if callable(act):
        return act
    act = act.lower()
    if act in ("relu",):
        return nn.ReLU()
    if act in ("gelu",):
        return nn.GELU()
    if act in ("tanh",):
        return nn.Tanh()
    if act in ("swish", "silu"):
        return nn.SiLU()
    return nn.GELU()

class UNetFeatureExtractor(nn.Module):
    """UNet-based feature extractor that outputs feature maps instead of reconstructed images"""
    
    def __init__(self, config: UNetConfig):
        super().__init__()
        self.config = config
        
        # Input projection
        self.conv_in = nn.Conv2d(config.in_channels, config.base_channels, 3, padding=1)
        
        # Conditional embedding
        if config.cond_input_dim is not None:
            self.cond_proj = nn.Sequential(
                nn.Linear(config.cond_input_dim, config.cond_embd_dim),
                nonlinearity(config.activation),
                nn.Linear(config.cond_embd_dim, config.cond_embd_dim)
            )
        else:
            self.cond_proj = None
        
        # Build channel dimensions
        ch_mult = [1] + config.channel_multipliers
        
        downs = []
        down_channels = []
        current_res = config.input_resolution
        
        for i in range(len(config.channel_multipliers)):
            in_ch = config.base_channels * ch_mult[i]
            out_ch = config.base_channels * ch_mult[i + 1]
            
            res_blocks = []
            for j in range(config.block_depth):
                block_in_ch = in_ch if j == 0 else out_ch
                res_blocks.append(
                    ResidualBlock(block_in_ch, out_ch, config.activation, config.dropout, conditional_dim=config.cond_embd_dim)
                )
            
            # Attention block (optional)
            use_attn = config.use_attention and current_res in config.attention_resolutions
            attn_block = AttentionBlock(out_ch) if use_attn else nn.Identity()
            
            # Downsample
            downsample = DownsampleBlock(out_ch, config.use_conv_in_downsample)
            
            down_block = nn.Module()
            down_block.res_blocks = nn.ModuleList(res_blocks)
            down_block.attn = attn_block
            down_block.downsample = downsample
            
            downs.append(down_block)
            down_channels.append(out_ch)
            current_res //= 2
            
        self.downs = nn.ModuleList(downs)
        
        # Middle blocks
        mid_ch = config.base_channels * config.channel_multipliers[-1]
        use_mid_attn = config.use_attention and current_res in config.attention_resolutions
        self.mid_block1 = ResidualBlock(mid_ch, mid_ch, config.activation, config.dropout, attn=use_mid_attn, conditional_dim=config.cond_embd_dim)
        self.mid_block2 = ResidualBlock(mid_ch, mid_ch, config.activation, config.dropout, attn=use_mid_attn, conditional_dim=config.cond_embd_dim)
        
        # Output projection to produce 2D images for base model
        self.output_proj = nn.Sequential(
            normalize(mid_ch),
            nonlinearity(config.activation),
            nn.Conv2d(mid_ch, config.out_channels, 3, padding=1)
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: Optional[torch.Tensor] = None
    ):
        # Handle 3D input [B, C, D, H, W] by processing slice by slice
        if x.ndim == 5:
            batch_size, channels, depth, height, width = x.shape
            # Reshape to [B*D, C, H, W]
            x = x.view(batch_size * depth, channels, height, width)
            process_3d = True
        else:
            batch_size, depth = x.shape[0], 1
            process_3d = False
        
        # Process conditional embedding
        if cond is not None and self.cond_proj is not None:
            if process_3d:
                # Repeat conditional for each slice
                cond = cond.unsqueeze(1).repeat(1, depth, 1).view(batch_size * depth, -1)
            cond_embd = self.cond_proj(cond)
        else:
            cond_embd = None
        
        # Forward pass through UNet encoder
        h = self.conv_in(x)
        
        for down_block in self.downs:
            for res_block in down_block.res_blocks:
                h = res_block(h, cond_embd)
            h = down_block.attn(h)
            h = down_block.downsample(h)
        
        # Middle blocks
        h = self.mid_block1(h, cond_embd)
        h = self.mid_block2(h, cond_embd)
        
        # Generate output images
        output = self.output_proj(h)  # [B*D, C, H, W] or [B, C, H, W]
        
        if process_3d:
            # Reshape back to [B, D, C, H, W] and take middle slice
            output = output.view(batch_size, depth, *output.shape[1:])
            # Take middle slice for base model input
            middle_idx = depth // 2
            output = output[:, middle_idx]  # [B, C, H, W]
        
        return output


class UNet(nn.Module):
    """Original UNet implementation for reconstruction tasks"""
    
    def __init__(self, config: UNetConfig):
        super().__init__()
        self.config = config
        # Input projection
        self.conv_in = nn.Conv2d(config.in_channels, config.base_channels, 3, padding=1)
        if config.cond_input_dim is not None:
            self.cond_proj = nn.Sequential(
                nn.Linear(config.cond_input_dim, config.cond_embd_dim),
                nonlinearity(config.activation),
                nn.Linear(config.cond_embd_dim, config.cond_embd_dim)
            )
        
        # Build channel dimensions
        ch_mult = [1] + config.channel_multipliers
        
        downs = []
        down_channels = []
        current_res = config.input_resolution
        
        for i in range(len(config.channel_multipliers)):
            in_ch = config.base_channels * ch_mult[i]
            out_ch = config.base_channels * ch_mult[i + 1]
            
            res_blocks = []
            for j in range(config.block_depth):
                block_in_ch = in_ch if j == 0 else out_ch
                res_blocks.append(
                    ResidualBlock(block_in_ch, out_ch, config.activation, config.dropout, conditional_dim=config.cond_embd_dim)
                )
            
            # Attention block (optional)
            use_attn = config.use_attention and current_res in config.attention_resolutions
            attn_block = AttentionBlock(out_ch) if use_attn else nn.Identity()
            
            # Downsample
            downsample = DownsampleBlock(out_ch, config.use_conv_in_downsample)
            
            down_block = nn.Module()
            down_block.res_blocks = nn.ModuleList(res_blocks)
            down_block.attn = attn_block
            down_block.downsample = downsample
            
            downs.append(down_block)
            down_channels.append(out_ch)
            current_res //= 2
            
        self.downs = nn.ModuleList(downs)
        
        # Middle blocks
        mid_ch = config.base_channels * config.channel_multipliers[-1]
        use_mid_attn = config.use_attention and current_res in config.attention_resolutions
        self.mid_block1 = ResidualBlock(mid_ch, mid_ch, config.activation, config.dropout, attn=use_mid_attn, conditional_dim=config.cond_embd_dim)
        self.mid_block2 = ResidualBlock(mid_ch, mid_ch, config.activation, config.dropout, attn=use_mid_attn, conditional_dim=config.cond_embd_dim)
        
        # Upsampling path
        ups = []
        current_res = config.input_resolution // (2 ** len(config.channel_multipliers))
        
        for i in reversed(range(len(config.channel_multipliers))):
            current_res *= 2
            out_ch = config.base_channels * ch_mult[i + 1]
            skip_ch = down_channels[i]
            
            if i == len(config.channel_multipliers) - 1:
                upsample_in_ch = mid_ch
            else:
                upsample_in_ch = config.base_channels * ch_mult[i + 2]
            
            upsample = UpsampleBlock(upsample_in_ch, config.use_conv_in_upsample)
            
            # Residual blocks
            res_blocks = []
            for j in range(config.block_depth):
                if j == 0:
                    block_in_ch = upsample_in_ch + skip_ch
                    block_out_ch = out_ch
                else:
                    block_in_ch = out_ch
                    block_out_ch = out_ch
                res_blocks.append(
                    ResidualBlock(block_in_ch, block_out_ch, config.activation, config.dropout, conditional_dim=config.cond_embd_dim))
            
            # Attention block (optional)
            use_attn = config.use_attention and current_res in config.attention_resolutions
            attn_block = AttentionBlock(out_ch) if use_attn else nn.Identity()
            
            up_block = nn.Module()
            up_block.upsample = upsample
            up_block.res_blocks = nn.ModuleList(res_blocks)
            up_block.attn = attn_block
            
            ups.append(up_block)
            
        self.ups = nn.ModuleList(ups)
        
        # Output projection
        final_ch = config.base_channels * ch_mult[1]
        self.conv_out = nn.Sequential(
            normalize(final_ch),
            nonlinearity(config.activation),
            nn.Conv2d(final_ch, config.out_channels, 3, padding=1)
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: Optional[torch.Tensor] = None
    ):
        h = self.conv_in(x)
        if cond is not None:
            cond = self.cond_proj(cond)
        # Store skip connections
        skip_connections = []
        
        for down_block in self.downs:
            for res_block in down_block.res_blocks:
                h = res_block(h, cond)
            h = down_block.attn(h)
            skip_connections.append(h)
            h = down_block.downsample(h)
        
        h = self.mid_block1(h, cond)
        h = self.mid_block2(h, cond)
        
        for up_block in self.ups:
            h = up_block.upsample(h)
            skip = skip_connections.pop()
            h = torch.cat([h, skip], dim=1)
            
            for res_block in up_block.res_blocks:
                h = res_block(h, cond)
        
            h = up_block.attn(h)
        
        return self.conv_out(h)
    

def get_unet(**config_params):
    config = UNetConfig(**config_params)
    return UNet(config)


def get_unet_feature_extractor(**config_params):
    """Create UNet feature extractor for preprocessing volumes"""
    config = UNetConfig(**config_params)
    return UNetFeatureExtractor(config)



class MainModel(nn.Module):
    def __init__(
        self, 
        config: MainConfig, 
        feature_ext=None,
        custom_head: Optional[nn.Module] = None
    ):
        super().__init__()
        self.config = config
        self.feature_ext = feature_ext
        
        # Initialize base model
        self.base_model = AutoModel.from_pretrained(
            config.base_model_id, 
            trust_remote_code=config.trust_remote_code
        )

        self.set_base_model_training(config.freeze_base)

        # Infer base model feature dimension
        self.base_feature_dim = self._infer_feature_dim(config)
        if self.base_feature_dim is None:
            raise ValueError(
                "Could not infer feature dim from base model config. "
                "Set config.feature_dim to the correct embedding size (e.g. 768)."
            )

        # Build classifier head
        self.num_labels = config.num_labels
        if config.head_type == "custom":
            if custom_head is None:
                raise ValueError("custom_head must be provided when config.head_type == 'custom'")
            self.classifier = custom_head
        elif config.head_type == "linear":
            self.classifier = nn.Sequential(
                nn.Dropout(config.head_dropout),
                nn.Linear(self.base_feature_dim, self.num_labels)
            )
            self._init_linear(self.classifier[-1])
        elif config.head_type == "mlp":
            layers = []
            in_dim = self.base_feature_dim
            act_module = _get_activation(config.head_activation)
            for h in config.head_hidden_sizes:
                layers.append(nn.Linear(in_dim, h))
                layers.append(act_module)
                if config.head_dropout and config.head_dropout > 0:
                    layers.append(nn.Dropout(config.head_dropout))
                in_dim = h
            layers.append(nn.Linear(in_dim, self.num_labels))
            self.classifier = nn.Sequential(*layers)
            # Init last linear
            self._init_linear(self.classifier[-1])
        else:
            raise ValueError(f"Unknown head_type: {config.head_type}")
        
    def set_base_model_training(self, training):
        for p in self.base_model.parameters():
            p.requires_grad = training

    def _infer_feature_dim(self, config: MainConfig) -> Optional[int]:
        if config.feature_dim is not None:
            return config.feature_dim

        mc = getattr(self.base_model, "config", None)
        if mc is None:
            return None
        for attr in ("hidden_size", "embed_dim", "d_model", "feature_size", "num_features"):
            if hasattr(mc, attr):
                val = getattr(mc, attr)
                if isinstance(val, int):
                    return val
        if hasattr(mc, "hidden_sizes") and isinstance(mc.hidden_sizes, (list, tuple)) and len(mc.hidden_sizes) > 0:
            last = mc.hidden_sizes[-1]
            if isinstance(last, int):
                return last
        return None

    def _init_linear(self, layer: nn.Module):
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def _get_pooled_features(self, outputs: Any, pooling: str = "cls"):
        if hasattr(outputs, "pooler_output"):
            return outputs.pooler_output
        if hasattr(outputs, "pooled_output"):
            return outputs.pooled_output
        last = None
        if hasattr(outputs, "last_hidden_state"):
            last = outputs.last_hidden_state
        elif isinstance(outputs, (tuple, list)) and len(outputs) > 0:
            candidate = outputs[0]
            if isinstance(candidate, torch.Tensor) and candidate.ndim == 3:
                last = candidate

        if last is not None:
            if pooling == "mean":
                return last.mean(dim=1)
            else:
                return last[:, 0, :]

        raise RuntimeError("Unable to extract features from base model outputs.")

    def forward(
        self,
        pixel_values: Optional[torch.Tensor] = None,
        cond: Optional[torch.Tensor] = None,
        **kwargs
    ):
        # Process input for base model
        pixel_values = self.feature_ext(pixel_values, cond)
      
        model_inputs = {"pixel_values": pixel_values}
        model_inputs.update(kwargs)
        outputs = self.base_model(**model_inputs)
        features = self._get_pooled_features(outputs, pooling=self.config.pooling)
       
        # Classification
        logits = self.classifier(features)
        return logits
