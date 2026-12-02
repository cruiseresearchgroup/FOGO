import torch
import torch.nn as nn
import torchvision.models as tvm

from .heads import *
from .resnet import ResNet
from .vgg import VGG
from .vit import ViT
from .base import Model, BaseBackbone
from .alexnet import AlexNet

def get_resnet18_CIFAR10():
    in_shape = (3, 32, 32)
    output_size = 10
    backbone = ResNet(
        net_type='resnet18',
        in_shape=in_shape,
        downsample=False,
        norm_type='bn',
        dropout=0,
    )
    fake_obs = torch.zeros((2, *in_shape))
    out = backbone(fake_obs)
    head = GAPHead(
        out.shape[1:],
        output_size,
        norm_type='none',
        activ_type='relu',
        drop_prob=0.0,
        hidden_dims=[512],
    )
    model = Model(backbone=backbone, head=head)
    return model

def get_resnet18_CIFAR100():
    in_shape = (3, 32, 32)
    output_size = 100
    backbone = ResNet(
        net_type='resnet18',
        in_shape=in_shape,
        downsample=False,
        norm_type='bn',
        dropout=0,
    )
    fake_obs = torch.zeros((2, *in_shape))
    out = backbone(fake_obs)
    head = GAPHead(
        out.shape[1:],
        output_size,
        norm_type='none',
        activ_type='relu',
        drop_prob=0.0,
        hidden_dims=[512],
    )
    model = Model(backbone=backbone, head=head)
    return model

def get_TinyViT_CIFAR100():
    in_shape = (3, 32, 32)
    output_size = 100
    backbone = ViT(
        net_type='vit_tiny',
        in_shape=in_shape,
        patch_size=4,
        dim=192,
        heads=3,
        dim_head=64,
        depth=12,
        mlp_dim=768,
        pool='cls',
        dropout=0,
        emb_dropout=0,
    )
    fake_obs = torch.zeros((2, *in_shape))
    out = backbone(fake_obs)
    head = MLPHead(
        out.shape[1:],
        output_size,
        norm_type='none',
        activ_type='relu',
        drop_prob=0.0,
        hidden_dims=[],
    )
    model = Model(backbone=backbone, head=head)
    return model

def get_VGG16_TinyImageNet():
    in_shape = (3, 64, 64)
    output_size = 200
    backbone = VGG(
        net_type='vgg16',
        in_shape=in_shape,
        norm_type='bn',
        dropout_prob=0,
    )
    fake_obs = torch.zeros((2, *in_shape))
    out = backbone(fake_obs)
    head = MLPHead(
        out.shape[1:],
        output_size,
        norm_type='none',
        activ_type='relu',
        drop_prob=0.0,
        hidden_dims=[1024, 1024],
    )
    model = Model(backbone=backbone, head=head)
    return model


"""
get_resnet18_PACS — drop this into models/__init__.py.

Returns a Model(backbone, head) for PACS:
  - backbone: torchvision ResNet-18 (ImageNet pretrained), fc + avgpool stripped
              outputs (n, 512, 7, 7) for 224x224 input
  - head:    GAPHead with 7 outputs (one per PACS class)

Why this approach (vs. retrofitting the custom ResNet in models/resnet.py)?
  - Custom ResNet uses downsample=False (3x3 stem, no maxpool) for CIFAR.
    This doesn't match torchvision ResNet-18 stem (7x7 stride-2 + maxpool),
    so torchvision pretrained weights won't load directly.
  - Custom ResNet renames bn -> norm and downsample -> shortcut, so even
    with downsample=True you'd need a state_dict key remap.
  - Easiest to just use torchvision and wrap it in BaseBackbone.
"""

class _ResNet18Backbone(BaseBackbone):
    """Wraps torchvision ResNet-18 layers up through layer4 (no avgpool, no fc).
    Output shape: (n, 512, 7, 7) for 224x224 input."""
    name = 'resnet18_imagenet'
 
    def __init__(self, in_shape, tv_model):
        super().__init__(in_shape)
        # Mark stem conv as input layer (matches the convention used elsewhere).
        tv_model.conv1.is_input_layer = True
        self.conv1   = tv_model.conv1
        self.bn1     = tv_model.bn1
        self.relu    = tv_model.relu
        self.maxpool = tv_model.maxpool
        self.layer1  = tv_model.layer1
        self.layer2  = tv_model.layer2
        self.layer3  = tv_model.layer3
        self.layer4  = tv_model.layer4
 
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x   # (n, 512, 7, 7) for 224x224 input
 
 
def get_resnet18_PACS(pretrained: bool = True):
    in_shape    = (3, 224, 224)
    output_size = 7
 
    weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    tv_model = tvm.resnet18(weights=weights)
 
    backbone = _ResNet18Backbone(in_shape=in_shape, tv_model=tv_model)
 
    fake_obs = torch.zeros((2, *in_shape))
    out = backbone(fake_obs)   # → (2, 512, 7, 7)
 
    head = GAPHead(
        out.shape[1:],          # (512, 7, 7)
        output_size,            # 7 PACS classes
        norm_type='none',
        activ_type='relu',
        drop_prob=0.0,
        hidden_dims=[],         # direct linear 512 → 7 (no MLP)
    )
    return Model(backbone=backbone, head=head)

def get_resnet18_TinyImageNet(downsample: bool = False):
    """
    downsample=False -> stem 3x3/stride-1, no maxpool.
                        64 -> 64 -> 32 -> 16 -> 8, out (512, 8, 8).
                        Mammoth / DER++ convention. ~4x the FLOPs of CIFAR-10.
    downsample=True  -> stem 7x7/stride-2 + maxpool, out (512, 2, 2).
                        ~8x cheaper, accuracy drops clearly at 64x64.
    """
    in_shape = (3, 64, 64)
    output_size = 200
    backbone = ResNet(
        net_type='resnet18',
        in_shape=in_shape,
        downsample=downsample,
        norm_type='bn',
        dropout=0,
    )
    fake_obs = torch.zeros((2, *in_shape))
    out = backbone(fake_obs)
    head = GAPHead(
        out.shape[1:],
        output_size,
        norm_type='none',
        activ_type='relu',
        drop_prob=0.0,
        hidden_dims=[512],      # -> fc [512,512] then classifier [200,512]
    )
    return Model(backbone=backbone, head=head)

def get_alexnet_CIFAR100():
    """5-layer AlexNet of GPM (Saha et al. 2021), 10-task split CIFAR-100."""
    in_shape, output_size = (3, 32, 32), 100
    backbone = AlexNet(in_shape=in_shape, track_running_stats=False)
    fake = torch.zeros((2, *in_shape))
    out = backbone(fake)                       # (2, 2048, 1, 1)
    head = MLPHead(out.shape[1:], output_size,
                   norm_type='none', activ_type='relu',
                   drop_prob=0.0, hidden_dims=[])   # = GPM's bias-free fc3
    head.fc[0].bias.data.zero_()               # GPM heads are bias-free; keep it inert
    return Model(backbone=backbone, head=head)