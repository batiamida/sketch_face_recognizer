import torch.nn as nn
import torch


class ChannelAttentionLayer(nn.Module):
  def __init__(self, channels, reduction=4):
    super().__init__()
    hidden = max(1, channels // reduction)
    self.mlp = nn.Sequential(
        nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
        nn.ReLU(),
        nn.Conv2d(hidden, channels, kernel_size=1, bias=False))
    self.sigmoid = nn.Sigmoid()

  def forward(self, x):
    avg = torch.mean(x, dim=(2, 3), keepdim=True)
    mx = torch.amax(x, dim=(2, 3), keepdim=True)
    return self.sigmoid(self.mlp(avg) + self.mlp(mx)) * x


class SpatialAttentionLayer(nn.Module):
  def __init__(self, kernel_size=7):
    super().__init__()
    self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
    self.sigmoid = nn.Sigmoid()

  def forward(self, x):
    avg = torch.mean(x, dim=1, keepdim=True)
    mx = torch.amax(x, dim=1, keepdim=True)
    return self.sigmoid(self.conv(torch.cat([avg, mx], dim=1))) * x


class CBAM(nn.Module):
  def __init__(self, channels, reduction=4):
    super().__init__()
    self.channel_attention = ChannelAttentionLayer(channels, reduction)
    self.spatial_attention = SpatialAttentionLayer()

  def forward(self, x):
    return self.spatial_attention(self.channel_attention(x))


class PDTBlock(nn.Module):
  def __init__(self, in_channels=3, ch=4, out_channels=3):
    super().__init__()
    self.direct_conv = nn.Sequential(
        nn.Conv2d(in_channels, ch, kernel_size=1),
        nn.ReLU())
    self.avg_pool_conv = nn.Sequential(
        nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
        nn.Conv2d(in_channels, ch, kernel_size=1),
        nn.ReLU())
    self.conv5 = nn.Sequential(
        nn.Conv2d(in_channels, ch, kernel_size=1),
        nn.ReLU(),
        nn.Conv2d(ch, ch, kernel_size=5, padding=2),
        nn.ReLU())
    self.conv3 = nn.Sequential(
        nn.Conv2d(in_channels, ch, kernel_size=1),
        nn.ReLU(),
        nn.Conv2d(ch, ch, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(ch, ch, kernel_size=3, padding=1),
        nn.ReLU())
    self.cbam = CBAM(channels=4 * ch)
    self.out = nn.Conv2d(4 * ch, out_channels, kernel_size=1)

  def forward(self, x):
    stacked = torch.cat([
        self.direct_conv(x),
        self.avg_pool_conv(x),
        self.conv5(x),
        self.conv3(x)], dim=1)                                        # B x 4*ch x H x W
    return self.out(self.cbam(stacked))                              # B x 3 x H x W


# ---- IResNet backbone: the same definition insightface uses in recognition/arcface_torch ----
# Its state_dict keys match the official backbone.pth files, so they load directly.

class IBasicBlock(nn.Module):
  expansion = 1

  def __init__(self, inplanes, planes, stride=1, downsample=None):
    super().__init__()
    self.bn1 = nn.BatchNorm2d(inplanes, eps=1e-05)
    self.conv1 = nn.Conv2d(inplanes, planes, 3, 1, 1, bias=False)
    self.bn2 = nn.BatchNorm2d(planes, eps=1e-05)
    self.prelu = nn.PReLU(planes)
    self.conv2 = nn.Conv2d(planes, planes, 3, stride, 1, bias=False)
    self.bn3 = nn.BatchNorm2d(planes, eps=1e-05)
    self.downsample = downsample

  def forward(self, x):
    out = self.bn3(self.conv2(self.prelu(self.bn2(self.conv1(self.bn1(x))))))
    identity = x if self.downsample is None else self.downsample(x)
    return out + identity


class IResNet(nn.Module):
  fc_scale = 7 * 7                                                    # 112x112 input -> 7x7 final map

  def __init__(self, layers, num_features=512, dropout=0.0):
    super().__init__()
    self.inplanes = 64
    self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    self.bn1 = nn.BatchNorm2d(64, eps=1e-05)
    self.prelu = nn.PReLU(64)
    self.layer1 = self._make_layer(64, layers[0])
    self.layer2 = self._make_layer(128, layers[1])
    self.layer3 = self._make_layer(256, layers[2])
    self.layer4 = self._make_layer(512, layers[3])
    self.bn2 = nn.BatchNorm2d(512, eps=1e-05)
    self.dropout = nn.Dropout(p=dropout)
    self.fc = nn.Linear(512 * self.fc_scale, num_features)
    self.features = nn.BatchNorm1d(num_features, eps=1e-05)

  def _make_layer(self, planes, blocks):
    downsample = nn.Sequential(
        nn.Conv2d(self.inplanes, planes, 1, 2, bias=False),
        nn.BatchNorm2d(planes, eps=1e-05))
    layers = [IBasicBlock(self.inplanes, planes, stride=2, downsample=downsample)]
    self.inplanes = planes
    layers += [IBasicBlock(planes, planes) for _ in range(1, blocks)]
    return nn.Sequential(*layers)

  def forward(self, x):
    x = self.prelu(self.bn1(self.conv1(x)))
    x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
    x = self.dropout(torch.flatten(self.bn2(x), 1))
    return self.features(self.fc(x))


def iresnet100(weights=None):
  """IResNet-100. weights: path to an insightface backbone.pth (optional)."""
  model = IResNet([3, 13, 30, 3])
  if weights:
    model.load_state_dict(torch.load(weights, map_location="cpu"))
  return model


def iresnet50(weights=None):
  """IResNet-50, the architecture behind buffalo_l's w600k_r50."""
  model = IResNet([3, 4, 14, 3])
  if weights:
    model.load_state_dict(torch.load(weights, map_location="cpu"))
  return model


class SketchPDTModel(nn.Module):
  """Frozen IResNet backbone with a trainable PDT block in front, used on the sketch path only."""

  def __init__(self, backbone, ch=4):
    super().__init__()
    self.backbone = backbone
    for p in self.backbone.parameters():
      p.requires_grad = False
    self.projection = PDTBlock(in_channels=3, ch=ch, out_channels=3)

  def train(self, mode=True):
    super().train(mode)
    self.backbone.eval()
    return self

  def forward(self, x):
    return self.backbone(self.projection(x))                         # gradients pass through the frozen backbone
