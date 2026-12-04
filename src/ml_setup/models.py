"""ResNet models for single-channel maps and three-channel image experiments.

conv1 is always randomly initialized, including for RGB, matching the existing
experiments. Default: train conv1/fc only and freeze BatchNorm statistics.
The state_dict keys remain compatible with the notebook models.
"""
import torch
import torchvision.models as models
import torch.nn as nn

class CustomResNet50(models.ResNet):
    def __init__(self, num_classes=10, pretrained=True, *, in_channels=1,
                 freeze_backbone=False, freeze_batchnorm=True):
        super().__init__(models.resnet.Bottleneck, [3, 4, 6, 3], num_classes=num_classes)
        self.freeze_batchnorm = freeze_batchnorm
        self.conv1 = nn.Conv2d(in_channels, out_channels=64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained:
            weights = models.ResNet50_Weights.IMAGENET1K_V1
            state = weights.get_state_dict(progress=True)
            state = {k: v for k, v in state.items()
                     if not (k.startswith("conv1.") or k.startswith("fc."))}
            self.load_state_dict(state, strict=False)
        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_out", nonlinearity="relu")
        # Preserve the chosen experiment: train only the new conv1 and fc.
        for parameter in self.parameters():
            parameter.requires_grad = not freeze_backbone
        for layer in (self.conv1, self.fc):
            for parameter in layer.parameters():
                parameter.requires_grad = True

    def train(self, mode=True):
        super().train(mode)
        # requires_grad=False does not freeze BatchNorm running statistics.
        # Keep the frozen backbone statistics fixed as well.
        for module in self.modules():
            if self.freeze_batchnorm and isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self
    # Inherit ResNet.forward: it already supports the configured conv1.


# definition of generic narrowed ResNet models
class _NarrowCustomResNet50(CustomResNet50):
    """Share bottleneck narrowing and checkpoint transfer across variants."""
    def __init__(self, num_classes=10, *, in_channels=1,
                 freeze_backbone=False, freeze_batchnorm=True):
        super().__init__(num_classes, pretrained=False, in_channels=in_channels,
                         freeze_backbone=freeze_backbone, freeze_batchnorm=freeze_batchnorm)
        for stage_name in self._narrow_stages:
            stage = getattr(self, stage_name)
            for index, block in enumerate(stage):
                # Keep the residual projection, stride, and output width.
                # In TorchVision, base_width=32 halves the internal width.
                narrow_block = models.resnet.Bottleneck(
                    block.conv1.in_channels, block.conv3.out_channels // block.expansion,
                    stride=block.stride, downsample=block.downsample, base_width=32,
                )
                for conv in (narrow_block.conv1, narrow_block.conv2, narrow_block.conv3):
                    nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
                stage[index] = narrow_block.requires_grad_(not freeze_backbone)

    def load_full_width_state_dict(self, state_dict):
        """Initialize from a trained CustomResNet50 with matching input and classes."""
        narrowed_state = dict(state_dict)
        for stage_name in self._narrow_stages:
            for index, block in enumerate(getattr(self, stage_name)):
                prefix = f"{stage_name}.{index}."
                first_weight = state_dict[prefix + "conv1.weight"]
                second_weight = state_dict[prefix + "conv2.weight"]
                third_weight = state_dict[prefix + "conv3.weight"]
                width = block.conv1.out_channels

                # The source must have twice the target's internal width.
                full_width = 2 * width
                if (first_weight.shape[0] != full_width
                        or second_weight.shape[:2] != (full_width, full_width)
                        or third_weight.shape[1] != full_width):
                    raise ValueError(f"Expected full-width ResNet50 weights for {stage_name}.{index}.")

                # Keep filters with the largest L1 norms. Score conv2 after
                # restricting its inputs to the conv1 filters that survived.
                first_channels = first_weight.abs().sum(dim=(1, 2, 3)).topk(width).indices.sort().values
                second_inputs = second_weight.index_select(1, first_channels)
                second_channels = second_inputs.abs().sum(dim=(1, 2, 3)).topk(width).indices.sort().values

                narrowed_state[prefix + "conv1.weight"] = first_weight.index_select(0, first_channels)
                narrowed_state[prefix + "conv2.weight"] = second_inputs.index_select(0, second_channels)
                narrowed_state[prefix + "conv3.weight"] = third_weight.index_select(1, second_channels)

                # BatchNorm affine parameters and running statistics follow the
                # selected channels. Scalar batch counters are copied unchanged.
                for name, channels in (("bn1", first_channels), ("bn2", second_channels)):
                    for field in ("weight", "bias", "running_mean", "running_var"):
                        key = f"{prefix}{name}.{field}"
                        narrowed_state[key] = state_dict[key].index_select(0, channels)

        return self.load_state_dict(narrowed_state, strict=True)


class CustomResNet50_15M(_NarrowCustomResNet50):
    """ResNet50 with 256 internal channels in each layer4 bottleneck."""

    _narrow_stages = ("layer4",)


class CustomResNet50_11M(_NarrowCustomResNet50):
    """ResNet50 with 128 internal channels in layer3 and 256 in layer4."""

    _narrow_stages = ("layer3", "layer4")


# Model: One Channel ResNet18
class CustomResNet18(models.ResNet):
    def __init__(self, num_classes, pretrained=True, *, in_channels=1, freeze_backbone=True, freeze_batchnorm=True):
        super().__init__(models.resnet.BasicBlock, [2,2,2,2], num_classes=num_classes) # recall the BasicBlocks, used in the standard implementation of ResNet18
        self.freeze_batchnorm=freeze_batchnorm
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=64, kernel_size=7, stride=2, padding=3, bias=False)

        # define and upload the weights before assigning them to the class
        if pretrained:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            state = weights.get_state_dict(progress=True)
            state = {k: v for k,v in state.items()
                     if not (k.startswith("conv1.") or k.startswith("fc."))}
            self.load_state_dict(state, strict=False) 
        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_out", nonlinearity="relu")

        # if "freeze_backbone = True", only the first and the last layer will be trained
        for parameter in self.parameters():
            parameter.requires_grad = not freeze_backbone
        for layer in (self.conv1, self.fc):
            for parameter in layer.parameters():
                parameter.requires_grad = True

    def train(self, mode=True):
        super().train(mode) # recall the "train" method from the parent class (model.ResNet)

        # set in evaluation mode all the BatchNorm layers, to avoid their training
        for module in self.modules():
            if self.freeze_batchnorm and isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    # Inherit ResNet.forward from the parent class: it already supports the configured conv1



class _CifarResidualBlock(nn.Module):
    """Two 3x3 convolutions with the parameter-free CIFAR option-A shortcut."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.stride = stride
        self.out_channels = out_channels
        # Padding preserves resolution for stride 1; stride 2 halves it.
        # BatchNorm has its own offset (=bias), so convolution biases are unnecessary.
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        # Each convolution needs separate running statistics and affine weights.
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        # The main branch learns a residual correction to the shortcut.
        residual = self.relu(self.bn1(self.conv1(x)))
        residual = self.bn2(self.conv2(residual))

        # Skip connection (called "shortcut"). It has to match the shape of
        # the output of a block, so with "stride" parameter it possible to
        # set that. stride=1 keeps the input resolution for each channel;
        # stride=2 halves it.
        shortcut = x[:, :, ::self.stride, ::self.stride]
        extra_channels = self.out_channels - shortcut.shape[1]
        if extra_channels:
            left = extra_channels // 2
            right = extra_channels - left
            # new_zeros inherits x's device and dtype (including on CUDA).
            shape = (x.shape[0], left, shortcut.shape[2], shortcut.shape[3])
            right_shape = (x.shape[0], right, shortcut.shape[2], shortcut.shape[3])
            shortcut = torch.cat((x.new_zeros(shape), shortcut,
                                  x.new_zeros(right_shape)), dim=1)

        # Both branches now have the same [batch, channels, height, width].
        return self.relu(residual + shortcut)


class CustomResNet20(nn.Module):
    """CIFAR ResNet20, trained from scratch on single-channel feature maps.

    Depth: one stem convolution + nine two-convolution blocks + one classifier.
    Stage widths are 16/32/64; option-A shortcuts have no learned parameters.
    No ImageNet weights, frozen layers, or initial max-pooling are used.
    At 224x224, stage resolutions are 224x224, 112x112, and 56x56.
    """

    def __init__(self, num_classes=10, *, in_channels=1, downsampling=False):
        super().__init__()
        if type(num_classes) is not int or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        if type(in_channels) is not int or in_channels < 1:
            raise ValueError("in_channels must be a positive integer")
        
        # Unlike the ImageNet stem (7x7, stride 2, max-pool), this small
        # 3x3 stem keeps all spatial positions of the input representation.
        stride = 2 if downsampling else 1
        self.conv1 = nn.Conv2d(in_channels, out_channels=16, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)

        # Each stage has three blocks. Only the first block of stages 2/3
        # changes width and resolution; the other shortcuts are identities.
        self.layer1 = self._make_stage(16, 16, stride=1)
        self.layer2 = self._make_stage(16, 32, stride=2)
        self.layer3 = self._make_stage(32, 64, stride=2)
        # Average every channel over space, regardless of input resolution.
        # This avoids a large classifier tied to the 224x224 image size.
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

        # All weights start here, rather than being copied from a larger model.
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    @staticmethod
    def _make_stage(in_channels, out_channels, stride):
        return nn.Sequential(
            _CifarResidualBlock(in_channels, out_channels, stride),
            _CifarResidualBlock(out_channels, out_channels),
            _CifarResidualBlock(out_channels, out_channels),
        )

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)       # [batch, 64, 1, 1]
        x = torch.flatten(x, 1)   # [batch, 64]; preserve the batch dimension.
        # Return raw logits. CrossEntropyLoss applies log-softmax internally.
        return self.fc(x)


if __name__ == "__main__":
    "Test script for analyze the details of the models"


    model = CustomResNet50_15M()
    #print(model)

    for name, param in model.named_parameters():
        print(f"{name:20s} | shape: {str(tuple(param.shape)):15s} | grad: {param.requires_grad}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params} | Trainable: {trainable_params}")
