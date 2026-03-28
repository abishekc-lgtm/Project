# Import PyTorch for tensor operations
import torch
# Import random for random number generation
import random


# Define a buffer class to store and retrieve fake images for discriminator training stability
class ImageBuffer:
    # Initialize the buffer with a maximum size
    def __init__(self, max_size=50):
        # Set the maximum number of images to store
        self.max_size = max_size
        # Initialize an empty list to hold the buffered images
        self.data = []

    # Method to add new data and return a batch, possibly replacing old data
    def push_and_pop(self, data):
        # List to hold the data to return
        to_return = []
        # Iterate over each element in the input data batch
        for element in data.data:
            # Unsqueeze to add a batch dimension
            element = torch.unsqueeze(element, 0)
            # If buffer is not full, add the element and return it
            if len(self.data) < self.max_size:
                self.data.append(element)
                to_return.append(element)
            else:
                # If buffer is full, randomly decide whether to replace an old element or return the new one
                if random.uniform(0, 1) > 0.5:
                    # Replace a random element in the buffer
                    i = random.randint(0, self.max_size - 1)
                    # Return the old element (clone to avoid modifying)
                    to_return.append(self.data[i].clone())
                    # Replace with the new element
                    self.data[i] = element
                else:
                    # Return the new element without storing
                    to_return.append(element)
        # Concatenate the list of tensors into a single tensor
        return torch.cat(to_return)