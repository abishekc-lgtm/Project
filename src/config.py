# Import the PyTorch library for deep learning operations
import torch

# Define the number of epochs for training the CycleGAN model
EPOCHS = 200
# Define the batch size for training, set to 1 for unpaired image translation
BATCH_SIZE = 2
# Define the learning rate for the Adam optimizer
LR = 0.0002
# Define the beta1 parameter for the Adam optimizer, controlling the exponential decay rate for the first moment estimate
BETA1 = 0.5
# Define the beta2 parameter for the Adam optimizer, controlling the exponential decay rate for the second moment estimate
BETA2 = 0.999

# Define the number of input channels for the images (RGB has 3 channels)
INPUT_NC = 3
# Define the number of output channels for the generated images (RGB has 3 channels)
OUTPUT_NC = 3
# Define the number of residual blocks in the ResNet generator
N_RESIDUAL_BLOCKS = 9

# Define the weight for the adversarial loss in domain A
LAMBDA_A = 10.0
# Define the weight for the adversarial loss in domain B
LAMBDA_B = 10.0
# Define the weight for the identity loss to preserve color composition
LAMBDA_IDENTITY = 0.5

# Define the root directory for domain A images (RGB training images)
DATA_ROOT_A = 'data/flir_adas/images_rgb_train/data'
# Define the root directory for domain B images (thermal training images)
DATA_ROOT_B = 'data/flir_adas/images_thermal_train/data'

# Define the device to use for training, preferring CUDA if available, otherwise CPU
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Define the interval for logging training progress (every 100 iterations)
LOG_INTERVAL = 2000
# Define the interval for saving model checkpoints (every 10 epochs)
SAVE_EVERY_STEPS = 1000
#Define Image size
IMAGE_SIZE = 512
# Define the interval for saving generated images during training (every 1000 iterations)
IMAGE_SAVE_EVERY_STEPS = 2000
# Define the number of worker threads for loading data in parallel
# NUM_WORKERS = 4

