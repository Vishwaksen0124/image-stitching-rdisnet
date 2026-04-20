# Image Stitching with RDISNet

## This project implements an image stitching system using a deep learning-based approach (RDISNet). The goal is to fuse two images into a seamless panorama by aligning and blending the overlapping regions. The system consists of two primary steps:

1. Generating the dataset consisting of pairs of images and labels.
2. Training the model to learn the mapping between image pairs and their corresponding stitched output.

# Requirements
Python 3.7+
PyTorch
OpenCV
NumPy
torchvision
tqdm

# Dataset

The dataset is collected from COCO images website done preprocessing mentioned according to the paper.
It is available in `images` folder.


# Dataset Generation

Run the `python generateData.py` to create the dataset from images folder.

# Model Running

Run the `code.ipynb` file after the dataset is generated

# Results

After completion of the execution. Result is stored as `stiched_output.jpg` in the root folder.