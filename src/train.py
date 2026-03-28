# Import PyTorch for tensor operations and neural networks
import torch
# Import torch.nn for loss functions
import torch.nn as nn
# Import torch.optim for optimizers
import torch.optim as optim
# Import DataLoader for batching data
from torch.utils.data import DataLoader
# Import torchvision.transforms for image preprocessing
import torchvision.transforms as transforms
# Import tqdm for progress bars
from tqdm import tqdm
# Import os for file system operations
import os

# Import the CycleGAN model from the models module
from models import CycleGAN
# Import the UnpairedDataset class from the data module
from data.dataset import UnpairedDataset
# Import the ImageBuffer class from the utils module
from utils.buffer import ImageBuffer
# Import all configurations from the config module
from config import *


# Define the main training function
def train():
    # Define the image transformations: resize, random crop, horizontal flip, to tensor, and normalize
    transform = transforms.Compose([
        # Resize images to IMAGE_SIZE
        transforms.Resize(IMAGE_SIZE),
        # Randomly crop to IMAGE_SIZE
        transforms.RandomCrop(IMAGE_SIZE),
        # Randomly flip horizontally for data augmentation
        transforms.RandomHorizontalFlip(),
        # Convert PIL images to tensors
        transforms.ToTensor(),
        # Normalize to [-1, 1] with mean and std of 0.5
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # Create the dataset with the transformations
    dataset = UnpairedDataset(DATA_ROOT_A, DATA_ROOT_B, transform=transform)
    # Create the data loader with batch size, shuffling, and 4 workers
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)

    # Initialize the CycleGAN model and move to the specified device
    model = CycleGAN(INPUT_NC, OUTPUT_NC).to(DEVICE)

    # Define the loss functions: MSE for GAN, L1 for cycle and identity
    criterion_GAN = nn.MSELoss()
    criterion_cycle = nn.L1Loss()
    criterion_identity = nn.L1Loss()

    # Create optimizer for generators (G_AB and G_BA)
    optimizer_G = optim.Adam(
        # Combine parameters of both generators
        list(model.G_AB.parameters()) + list(model.G_BA.parameters()),
        lr=LR, betas=(BETA1, BETA2)
    )
    # Create optimizer for discriminator A
    optimizer_D_A = optim.Adam(model.D_A.parameters(), lr=LR, betas=(BETA1, BETA2))
    # Create optimizer for discriminator B
    optimizer_D_B = optim.Adam(model.D_B.parameters(), lr=LR, betas=(BETA1, BETA2))

    # Initialize buffers for fake images to stabilize training
    fake_A_buffer = ImageBuffer()
    fake_B_buffer = ImageBuffer()

    # Main training loop over epochs
    for epoch in range(EPOCHS):
        # Loop over batches in the dataloader with progress bar
        for i, batch in enumerate(tqdm(dataloader)):
            # Move real images from domains A and B to device
            real_A = batch['A'].to(DEVICE)
            real_B = batch['B'].to(DEVICE)

            # Train the generators
            optimizer_G.zero_grad()

            # Identity loss: ensure generators preserve input when applied to their own domain
            loss_id_A = criterion_identity(model.G_BA(real_A), real_A) * LAMBDA_IDENTITY
            loss_id_B = criterion_identity(model.G_AB(real_B), real_B) * LAMBDA_IDENTITY

            # GAN loss for generator AB: fool discriminator B
            fake_B = model.G_AB(real_A)
            pred_fake = model.D_B(fake_B)
            loss_GAN_AB = criterion_GAN(pred_fake, torch.ones_like(pred_fake))

            # GAN loss for generator BA: fool discriminator A
            fake_A = model.G_BA(real_B)
            pred_fake = model.D_A(fake_A)
            loss_GAN_BA = criterion_GAN(pred_fake, torch.ones_like(pred_fake))

            # Cycle loss: ensure A->B->A recovers original A
            recovered_A = model.G_BA(fake_B)
            loss_cycle_A = criterion_cycle(recovered_A, real_A) * LAMBDA_A

            # Cycle loss: ensure B->A->B recovers original B
            recovered_B = model.G_AB(fake_A)
            loss_cycle_B = criterion_cycle(recovered_B, real_B) * LAMBDA_B

            # Total generator loss
            loss_G = loss_id_A + loss_id_B + loss_GAN_AB + loss_GAN_BA + loss_cycle_A + loss_cycle_B
            # Backpropagate and update generators
            loss_G.backward()
            optimizer_G.step()

            # Train discriminator A
            optimizer_D_A.zero_grad()
            # Loss for real images: should predict 1
            pred_real = model.D_A(real_A)
            loss_D_real = criterion_GAN(pred_real, torch.ones_like(pred_real))

            # Loss for fake images: should predict 0
            fake_A_ = fake_A_buffer.push_and_pop(fake_A)
            pred_fake = model.D_A(fake_A_.detach())
            loss_D_fake = criterion_GAN(pred_fake, torch.zeros_like(pred_fake))

            # Total discriminator A loss
            loss_D_A = (loss_D_real + loss_D_fake) * 0.5
            # Backpropagate and update discriminator A
            loss_D_A.backward()
            optimizer_D_A.step()

            # Train discriminator B
            optimizer_D_B.zero_grad()
            # Loss for real images: should predict 1
            pred_real = model.D_B(real_B)
            loss_D_real = criterion_GAN(pred_real, torch.ones_like(pred_real))

            # Loss for fake images: should predict 0
            fake_B_ = fake_B_buffer.push_and_pop(fake_B)
            pred_fake = model.D_B(fake_B_.detach())
            loss_D_fake = criterion_GAN(pred_fake, torch.zeros_like(pred_fake))

            # Total discriminator B loss
            loss_D_B = (loss_D_real + loss_D_fake) * 0.5
            # Backpropagate and update discriminator B
            loss_D_B.backward()
            optimizer_D_B.step()

            # Log losses every LOG_INTERVAL steps
            if i % LOG_INTERVAL == 0:
                print(f'Epoch [{epoch}/{EPOCHS}], Step [{i}/{len(dataloader)}], '
                      f'Loss_G: {loss_G.item():.4f}, Loss_D_A: {loss_D_A.item():.4f}, Loss_D_B: {loss_D_B.item():.4f}')

        # Save model checkpoint every SAVE_INTERVAL epochs
        if (epoch + 1) % SAVE_INTERVAL == 0:
            torch.save(model.state_dict(), f'checkpoints/cyclegan_epoch_{epoch+1}.pth')


# Run the training function if this script is executed directly
if __name__ == '__main__':
    # Create the checkpoints directory if it doesn't exist
    os.makedirs('checkpoints', exist_ok=True)
    # Start training
    train()