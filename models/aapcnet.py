"""Active network from the supplied M_Model.py; parameter names retained."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from .res2net import res2net50_v1b_26w_4s

def save_feats_mean(x):
    b, c, h, w = x.shape
    if h == 256:
        with torch.no_grad():
            x = x.detach().cpu().numpy()
            x = np.transpose(x[0], (1, 2, 0))
            x = np.mean(x, axis=-1)
            x = x / max(float(np.max(x)), 1e-12)
            x = x * 255.0
            x = x.astype(np.uint8)
            x = cv2.applyColorMap(x, cv2.COLORMAP_JET)
            x = np.array(x, dtype=np.uint8)
            return x

class ResidualBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        self.relu = nn.ReLU()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c)
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=1, padding=0),
            nn.BatchNorm2d(out_c)
        )

    def forward(self, inputs):
        x1 = self.conv(inputs)
        x2 = self.shortcut(inputs)
        x = self.relu(x1 + x2)
        return x

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        # Adjust the number of input features for the fully connected layer
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio),
            nn.ReLU(),
            nn.Linear(in_channels // reduction_ratio, in_channels)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

    def forward(self, x):
        b, c, _, _ = x.shape
        avg_pooled = self.avg_pool(x).view(b, c)
        max_pooled = self.max_pool(x).view(b, c)
        avg_out = self.fc(avg_pooled)
        max_out = self.fc(max_pooled)
        channel_attention = torch.sigmoid(avg_out + max_out).unsqueeze(2).unsqueeze(3)
        return x * channel_attention

class SpatialAttention(nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()

    def forward(self, x):
        channel_avg = torch.mean(x, dim=1, keepdim=True)
        channel_max, _ = torch.max(x, dim=1, keepdim=True)
        spatial_attention = torch.sigmoid(channel_avg + channel_max)
        return x * spatial_attention

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class DecoderBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        # Initialize SpatialAttention without any arguments
        self.spatial_attention_up = SpatialAttention()
        self.spatial_attention_res = SpatialAttention()
        self.channel_attention = ChannelAttention(in_c[0] + in_c[1])

        # Upsample layer
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

        # Convolution block after upsampling
        self.conv_block = ConvBlock(in_c[0] + in_c[1], out_c)
        self.spatial_attention_res = SpatialAttention()

        # Residual blocks
        self.r1 = ResidualBlock(out_c, out_c)
        self.r2 = ResidualBlock(out_c, out_c)

    def forward(self, inputs, skip):
        # Apply Spatial Attention before upsampling
        x = self.spatial_attention_up(inputs)
        x = self.spatial_attention_res(x)
        
        # Upsample
        x = self.up(x)

        # Concatenate with skip connection
        x = torch.cat([x, skip], axis=1)

        # Apply Channel Attention
        x = self.channel_attention(x)

        # Apply Spatial Attention before convolution
        x = self.spatial_attention_res(x)

        # Convolution block
        x = self.conv_block(x)
        x = self.spatial_attention_res(x)

        # Residual blocks
        x = self.r1(x)
        x = self.r2(x)
        return x

class EnhancedASPP(nn.Module):
    def __init__(self, in_dims, out_dims, rates=[6, 12, 18]):
        super(EnhancedASPP, self).__init__()

        self.aspp_block1 = nn.Sequential(
            nn.Conv2d(in_dims, out_dims, 3, stride=1, padding=rates[0], dilation=rates[0]),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_dims),
        )
        self.aspp_block2 = nn.Sequential(
            nn.Conv2d(in_dims, out_dims, 3, stride=1, padding=rates[1], dilation=rates[1]),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_dims),
        )
        self.aspp_block3 = nn.Sequential(
            nn.Conv2d(in_dims, out_dims, 3, stride=1, padding=rates[2], dilation=rates[2]),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_dims),
        )

        # Global average pooling branch
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_dims, out_dims, 1, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_dims)
        )

        self.output = nn.Conv2d(len(rates) * out_dims + out_dims, out_dims, 1)  # Added out_dims for global_avg_pool
        self._init_weights()

    def forward(self, x):
        x1 = self.aspp_block1(x)
        x2 = self.aspp_block2(x)
        x3 = self.aspp_block3(x)
        x4 = self.global_avg_pool(x)
        x4 = F.interpolate(x4, size=x1.size()[2:], mode='bilinear', align_corners=True)
        out = torch.cat([x1, x2, x3, x4], dim=1)
        return self.output(out)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

class AsymmetricDilatedConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        # Asymmetric dilation: different dilation rates for height and width
        self.c1 = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=(3, 3), padding=(1, 1), dilation=(1, 1)),
            nn.BatchNorm2d(out_c),
            nn.ReLU()
        )

        self.c2 = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=(3, 3), padding=(2, 3), dilation=(2, 3)),
            nn.BatchNorm2d(out_c),
            nn.ReLU()
        )

        self.c3 = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=(3, 3), padding=(3, 6), dilation=(3, 6)),
            nn.BatchNorm2d(out_c),
            nn.ReLU()
        )

        self.c4 = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=(3, 3), padding=(4, 9), dilation=(4, 9)),
            nn.BatchNorm2d(out_c),
            nn.ReLU()
        )

        # Combine features from all layers
        self.c5 = nn.Sequential(
            nn.Conv2d(out_c * 4, out_c, kernel_size=1, padding=0),
            nn.BatchNorm2d(out_c),
            nn.ReLU()
        )

    def forward(self, inputs):
        x1 = self.c1(inputs)
        x2 = self.c2(inputs)
        x3 = self.c3(inputs)
        x4 = self.c4(inputs)
        x = torch.cat([x1, x2, x3, x4], axis=1)  # Concatenating along the channel dimension
        x = self.c5(x)  # Combining features
        return x

class AAPCNet(nn.Module):
    def __init__(self, pretrained=False, backbone_weights=None, variant="full"):
        # Non-full variants are candidate reconstructions, not recovered ablation code.
        if variant not in ("full", "without_dafm", "without_scfm", "baseline"):
            raise ValueError(variant)
        super().__init__()
        # ResNet50 backbone
        #backbone = resnet101(pretrained=True)
        backbone = res2net50_v1b_26w_4s(pretrained=pretrained, weights=backbone_weights)
        self.layer0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.layer1 = nn.Sequential(backbone.maxpool, backbone.layer1)
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        # ASPP and DilatedConv
        self.aspp = EnhancedASPP(1024, 256)
        self.dilated_conv = AsymmetricDilatedConv(1024, 256)
  
        self.d1 = DecoderBlock([512, 512], 256)
        self.d2 = DecoderBlock([256, 256], 128)
        self.d3 = DecoderBlock([128, 64], 64)
        self.d4 = DecoderBlock([64, 3], 32)

        self.variant = variant
        if variant in ("without_dafm", "baseline"):
            self.aspp = nn.Sequential(nn.Conv2d(1024, 256, 1), nn.BatchNorm2d(256), nn.ReLU())
            self.dilated_conv = nn.Sequential(nn.Conv2d(1024, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU())
        if variant in ("without_scfm", "baseline"):
            for name, channels in (("d1", 512+512), ("d2", 256+256), ("d3", 128+64), ("d4", 64+3)):
                block = getattr(self, name)
                block.spatial_attention_up = nn.Identity()
                block.spatial_attention_res = nn.Identity()
                block.channel_attention = ResidualBlock(channels, channels)
        # Output layer
        self.output = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x, heatmap=None):
        s0 = x
        s1 = self.layer0(s0)    
        s2 = self.layer1(s1)    
        s3 = self.layer2(s2)    
        s4 = self.layer3(s3)
 
        aspp_output = self.aspp(s4)
        dilated_conv_output = self.dilated_conv(s4)
        combined = torch.cat([aspp_output, dilated_conv_output], dim=1)

        d1 = self.d1(combined, s3)
        d2 = self.d2(d1, s2)
        d3 = self.d3(d2, s1)
        d4 = self.d4(d3, s0)

        y = self.output(d4)

        if heatmap is not None:
            hmap = save_feats_mean(d4)
            return hmap, y
        else:
            return y

# Compatibility with historical model name.
TResUnet = AAPCNet
