import cv2
import numpy as np
import random

def generate_mask2(image, mask, output_path, percentage=20, image_flag = False):
    """Sample a percentage of the valid mask pixels without replacement."""

    if image.shape[:2] != mask.shape[:2]:
        raise ValueError("Image and mask dimensions differ.")

    unoccluded = (mask > 0)

    unoccluded_pixels = np.sum(unoccluded)

    if unoccluded_pixels == 0:
        raise ValueError("Cannot sample an empty mask.")

    target_pixels = int(unoccluded_pixels * percentage / 100)

    if target_pixels == 0:
        raise ValueError(f"{percentage}% selects zero valid pixels.")

    unoccluded_coords = np.argwhere(unoccluded)

    selected_indices = random.sample(range(len(unoccluded_coords)), target_pixels)
    selected_coords = unoccluded_coords[selected_indices]

    mask2 = np.zeros_like(mask)

    for coord in selected_coords:
        y, x = coord[:2]
        mask2[y, x] = True

    if image_flag:
        mask2 = mask2.astype(np.uint8)*255

        cv2.imwrite(output_path, mask2)

    return mask2
