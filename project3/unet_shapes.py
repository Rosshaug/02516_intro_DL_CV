"""Print the U-Net feature-map shapes for a dummy forward pass (for the architecture sketch).

    python unet_shapes.py              # 256x256 and 512x512
    python unet_shapes.py --sizes 128
"""
import argparse

import torch

from lib.model.UNetModel import UNet


def shapes(model, size):
    rows = []
    hooks = []

    def add(label, mod, use_input=False):
        def hook(_, inp, out):
            t = inp[0] if use_input else out
            rows.append((label, tuple(t.shape[1:])))
        hooks.append(mod.register_forward_hook(hook))

    for i in range(4):
        add(f'enc{i}  conv+ReLU', getattr(model, f'enc_conv{i}'))
        add(f'enc{i}  max-pool', getattr(model, f'pool{i}'))
    add('bottleneck conv+ReLU', model.bottleneck_conv)
    for i in range(4):
        add(f'dec{i}  upsample x2', getattr(model, f'upsample{i}'))
        add(f'dec{i}  concat skip enc{3 - i}', getattr(model, f'dec_conv{i}'), use_input=True)
        add(f'dec{i}  conv' + ('+ReLU' if i < 3 else ' (logits)'), getattr(model, f'dec_conv{i}'))
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()
    # forward hooks fire in execution order, which interleaves conv and pool correctly
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sizes', type=int, nargs='+', default=[256, 512])
    args = parser.parse_args()
    model = UNet().eval()
    print(f'UNet parameters: {sum(p.numel() for p in model.parameters()):,}')
    for size in args.sizes:
        print(f'\nInput 3 x {size} x {size}   (C x H x W)')
        for label, (c, h, w) in shapes(model, size):
            print(f'  {label:28s} {c:4d} x {h:4d} x {w:4d}')


if __name__ == '__main__':
    main()
