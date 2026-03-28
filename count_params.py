import argparse
import os
import sys

# Ensure src package can be imported when running from repo root
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.models.cyclegan import Generator, Discriminator


def count_parameters(model):
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    import torch

    print("Device:", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    print("GPU index:", torch.cuda.current_device())
    print("GPU name:", torch.cuda.get_device_name(torch.cuda.current_device()))
    # parser = argparse.ArgumentParser(description="Count CycleGAN parameters")
    # parser.add_argument("--input_nc", type=int, default=3, help="Generator/Discriminator input channels")
    # parser.add_argument("--output_nc", type=int, default=3, help="Generator output channels")
    # parser.add_argument("--n_residual_blocks", type=int, default=9, help="Number of residual blocks in the Generator")
    # args = parser.parse_args()

    # gen = Generator(args.input_nc, args.output_nc, n_residual_blocks=args.n_residual_blocks)
    # disc = Discriminator(args.input_nc)

    # gen_params = count_parameters(gen)
    # disc_params = count_parameters(disc)
    # total_params = gen_params + disc_params

    # print("CycleGAN parameter count")
    # print("========================")
    # print(f"Generator (input_nc={args.input_nc}, output_nc={args.output_nc}, n_residual_blocks={args.n_residual_blocks}): {gen_params:,}")
    # print(f"Discriminator (input_nc={args.input_nc}): {disc_params:,}")
    # print(f"Total (G + D): {total_params:,}")


if __name__ == "__main__":
    main()
