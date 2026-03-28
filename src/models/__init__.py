# Import PyTorch for tensor operations
import torch
# Import torch.nn for neural network modules
import torch.nn as nn
# Import Generator and Discriminator classes from the cyclegan module
from .cyclegan import Generator, Discriminator


# Define the CycleGAN model class that combines generators and discriminators
class CycleGAN(nn.Module):
    # Initialize the CycleGAN with input and output channel counts
    def __init__(self, input_nc=3, output_nc=3):
        # Call the parent class constructor
        super(CycleGAN, self).__init__()
        # Create generator from domain A to B
        self.G_AB = Generator(input_nc, output_nc)  # A to B
        # Create generator from domain B to A
        self.G_BA = Generator(input_nc, output_nc)  # B to A
        # Create discriminator for domain A
        self.D_A = Discriminator(input_nc)  # Discriminator for A
        # Create discriminator for domain B
        self.D_B = Discriminator(input_nc)  # Discriminator for B

    # Define the forward pass for inference, translating from A to B
    def forward(self, x):
        # For inference, translate A to B
        return self.G_AB(x)