import cv2
import numpy as np

def create_motion_psf(kernel_size, length, angle):
    """Build a normalized line kernel at the specified angle in degrees."""

    psf = np.zeros(kernel_size, dtype=np.float32)

    center = (kernel_size[0] // 2, kernel_size[1] // 2)

    angle_rad = np.deg2rad(angle)
    dx = np.cos(angle_rad) * length / 2
    dy = np.sin(angle_rad) * length / 2
    start = (int(center[0] - dx), int(center[1] - dy))
    end = (int(center[0] + dx), int(center[1] + dy))

    cv2.line(psf, start, end, color=1.0, thickness=1)

    psf /= np.sum(psf)

    return psf

def motion_blur(image, length=15, angle=0, kernel_scale=1):
    """Apply the motion point-spread function with reflected image borders."""

    if image.dtype != np.uint8:
        image = cv2.convertScaleAbs(image)

    kernel_size = int(length * kernel_scale)
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel_size = (kernel_size, kernel_size)

    psf = create_motion_psf(kernel_size, length, angle)

    if len(image.shape) == 3:
        blurred = np.zeros_like(image, dtype=np.float32)
        for c in range(3):
            blurred[:, :, c] = cv2.filter2D(
                image[:, :, c].astype(np.float32),
                -1,
                psf,
                borderType=cv2.BORDER_REFLECT
            )

    else:
        blurred = cv2.filter2D(
            image.astype(np.float32),
            -1,
            psf,
            borderType=cv2.BORDER_REFLECT
        )

    return blurred
