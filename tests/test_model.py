import torch

from rescifar.model import build, n_params
from rescifar.train import augment, lr_at


def test_param_counts_match_paper():
    # Table 6: ResNet-20 0.27 M, ResNet-56 0.85 M; option A shortcuts add no parameters
    assert round(n_params(build("resnet20")) / 1e6, 2) == 0.27
    assert round(n_params(build("resnet56")) / 1e6, 2) == 0.85
    assert n_params(build("plain56")) == n_params(build("resnet56"))


def test_forward_shapes_and_depth():
    m = build("resnet56").eval()
    assert m(torch.randn(2, 3, 32, 32)).shape == (2, 10)
    convs = sum(isinstance(x, torch.nn.Conv2d) for x in m.modules())
    assert convs + 1 == 56                       # 55 conv layers + the fc layer


def test_plain_has_no_shortcut():
    m = build("plain20")
    assert not any(b.residual for b in m.layers)


def test_shortcut_downsamples_and_pads():
    b = build("resnet20").layers[3]              # first block of stage 2: 16 → 32 channels, stride 2
    s = b.shortcut(torch.ones(1, 16, 32, 32))
    assert s.shape == (1, 32, 16, 16) and s[:, :8].sum() == 0 and s[:, 24:].sum() == 0


def test_lr_schedule():
    assert lr_at(0) == 0.1 and abs(lr_at(32_000) - 0.01) < 1e-12 and abs(lr_at(63_999) - 0.001) < 1e-12


def test_augment_crops_and_flips():
    g = torch.Generator().manual_seed(0)
    x = torch.arange(32, dtype=torch.uint8).view(1, 1, 1, 32).expand(64, 3, 32, 32).contiguous()
    a = augment(x, g)
    assert a.shape == x.shape and a.dtype == torch.uint8
    assert (a == 0).any()                        # some crops shifted in zero padding
