# Import the os module to interact with the operating system, such as listing files in directories
import os
# Import matplotlib.pyplot for creating plots and displaying images
import matplotlib.pyplot as plt
# Import Image, ImageDraw, and ImageFont from PIL (Pillow) for image manipulation and drawing on images
from PIL import Image, ImageDraw, ImageFont
# Import random module to select random samples from lists
import random
# Import COCO class from pycocotools to handle COCO dataset annotations
from pycocotools.coco import COCO

# Define the path to the directory containing thermal training images
thermal_dir = 'data/flir_adas/images_thermal_train/data'
# Define the path to the COCO annotation JSON file for thermal images
annotation_file = 'data/flir_adas/images_thermal_train/coco.json'

# Initialize a COCO object with the annotation file to load and access annotations
coco = COCO(annotation_file)

# Load all category information from the COCO dataset
cats = coco.loadCats(coco.getCatIds())
# Create a dictionary mapping category IDs to category names for easy lookup
cat_names = {cat['id']: cat['name'] for cat in cats}
# Print the category names for verification
print(f"Categories: {cat_names}")

# Get a list of all image files in the thermal directory that end with '.jpg'
image_files = [f for f in os.listdir(thermal_dir) if f.endswith('.jpg')]

# Initialize an empty list to store filenames of images that have annotations
annotated_images = []
# Get all image IDs from the COCO dataset
img_ids = coco.getImgIds()
info = coco.loadImgs(img_ids[0])[0]
ann_ids = coco.getAnnIds(imgIds=img_ids[0], iscrowd=None)
print(f"annotation ids for first image: {ann_ids}")
print(f"Sample image info: {info}")

# Loop through each image ID to check for annotations
for img_id in img_ids:
    # Load the image information for the current image ID
    info = coco.loadImgs(img_id)[0]
    # Get annotation IDs for the current image, excluding crowd annotations
    ann_ids = coco.getAnnIds(imgIds=img_id, iscrowd=None)
    # If there are annotations for this image, add the filename to the list, removing the 'data/' prefix
    if ann_ids:  # If there are annotations
        annotated_images.append(info['file_name'].replace('data/', ''))

print(f"Total annotated images: {len(annotated_images)}")

# Check if there are fewer than 5 annotated images; if so, use all of them
if len(annotated_images) < 5:
    selected_images = annotated_images
else:
    # Otherwise, randomly select 5 images from the annotated ones
    selected_images = random.sample(annotated_images, 2)

# Create a figure with subplots: 1 row, 2 columns, with a figure size of 20x5 inches
fig, axes = plt.subplots(1, 2, figsize=(20, 5))

# Loop through the selected images with their indices
for i, img_file in enumerate(selected_images):
    # Construct the full path to the image file
    img_path = os.path.join(thermal_dir, img_file)
    # Open the image and convert it to RGB mode for consistency
    img = Image.open(img_path).convert('RGB')
    # Create a drawing context on the image to allow drawing shapes and text
    draw = ImageDraw.Draw(img)

    # Get all image IDs again (this could be optimized, but done for clarity)
    img_ids = coco.getImgIds()
    # Initialize a variable to hold the image info if found
    img_info = None
    # Loop through image IDs to find the one matching the current filename
    for img_id in img_ids:
        # Load image info for the current ID
        info = coco.loadImgs(img_id)[0]
        # Check if the filename matches the current image file with 'data/' prefix
        if info['file_name'] == 'data/' + img_file:
            # If match found, store the info and break the loop
            img_info = info
            break

    # If image info was found
    if img_info:
        # Get annotation IDs for the image, excluding crowds
        ann_ids = coco.getAnnIds(imgIds=img_info['id'], iscrowd=None)
        # Load the actual annotation data
        anns = coco.loadAnns(ann_ids)
        # Print the number of annotations for the current image
        print(f"Image {img_file}: {len(anns)} annotations")

        # Loop through each annotation
        for ann in anns:
            # Extract the bounding box coordinates [x, y, width, height]
            bbox = ann['bbox']  # [x, y, width, height]
            # print(f"Annotation bbox: {bbox}")
            # Get the category ID of the annotation
            cat_id = ann['category_id']
            # print(f"Annotation category ID: {cat_id}")
            # Get the category name from the dictionary, defaulting to 'unknown' if not found
            cat_name = cat_names.get(cat_id, 'unknown')
            # print(f"Annotation category name: {cat_name}")

            # Draw a red rectangle on the image using the bounding box coordinates
            draw.rectangle([bbox[0], bbox[1], bbox[0]+bbox[2], bbox[1]+bbox[3]], outline='red', width=2)

            # Draw the category name as text just above the bounding box
            draw.text((bbox[0], bbox[1]-10), cat_name, fill='red')

    # Display the annotated image in the corresponding subplot
    axes[i].imshow(img)
    # Set the title of the subplot to show the image number and annotation count
    axes[i].set_title(f'Image {i+1}: {len(anns)} annotations')
    # Turn off the axis labels and ticks for a cleaner display
    axes[i].axis('off')

# Adjust the layout of the subplots to prevent overlapping
plt.tight_layout()
# Display the figure with all subplots
plt.show()
