import cv2
import numpy as np
import os
from random import uniform, randint

def generate_I1_I2_Ilabel_for_folder(input_folder, output_path):
    # Create the output directory if it doesn't exist
    os.makedirs(output_path, exist_ok=True)

    # Initialize a counter for naming
    counter = 1

    # Process each image in the input folder
    for filename in os.listdir(input_folder):
        if not (filename.endswith('.jpg') or filename.endswith('.png') or filename.endswith('.jpeg')):
            continue

        # Load the image
        image_path = os.path.join(input_folder, filename)
        img = cv2.imread(image_path)
        if img is None:
            print(f"Failed to load {filename}. Skipping...")
            continue

        height, width, _ = img.shape

        # Define random shift and perturbation parameters
        shift_ratio = uniform(0.2, 0.9)
        perturbation = randint(10, 50)  # Perturbation range in pixels

        # Define the size of the overlapping region
        box = int(width * shift_ratio)
        I1 = img[:, :box]  # Left part of the image

        # Generate perturbed coordinates for I2
        original_corners = np.float32([
            [box, 0],
            [width, 0],
            [width, height],
            [box, height]
        ])
        perturbed_corners = np.float32([
            [box + randint(-perturbation, perturbation), randint(-perturbation, perturbation)],
            [width + randint(-perturbation, perturbation), randint(-perturbation, perturbation)],
            [width + randint(-perturbation, perturbation), height + randint(-perturbation, perturbation)],
            [box + randint(-perturbation, perturbation), height + randint(-perturbation, perturbation)],
        ])

        # Compute the homography matrix
        h_matrix = cv2.getPerspectiveTransform(original_corners, perturbed_corners)

        # Warp the second part of the image
        I2_warped = cv2.warpPerspective(img, h_matrix, (width, height))
        I2 = I2_warped[:, box:] if box < width else I2_warped

        # Ensure I2 has the correct width
        if I2.shape[1] != (width - box):
            I2 = cv2.resize(I2, (width - box, height))

        # Create the stitched image
        label = np.concatenate((I1, I2), axis=1)

        # Save the outputs with the specified naming convention
        cv2.imwrite(f"{output_path}/I1_{counter}.jpg", I1)
        cv2.imwrite(f"{output_path}/I2_{counter}.jpg", I2)
        cv2.imwrite(f"{output_path}/label_{counter}.jpg", label)

        print(f"Processed {filename}: I1_{counter}, I2_{counter}, label_{counter} saved.")
        counter += 1

    print("All images processed successfully.")

# Example usage
input_folder = "images"  # Folder containing input images
output_path = "dataset"  # Single output folder for all results
generate_I1_I2_Ilabel_for_folder(input_folder, output_path)
