
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

# Define paths
IMAGE_PATH = r"C:\Users\0210r\Downloads\DIV2K\DIV2K_train_HR\DIV2K_train_HR\0001.png"

OUTPUT_PATH = r"C:\Users\0210r\Downloads\Intelligent_Image_Processing\outputs"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# Read original image
image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError("Image could not be loaded. Check IMAGE_PATH.")

# Convert BGR to RGB
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Resize image
resized_image = cv2.resize(image, (512, 512))

# Normalize image
normalized_image = resized_image.astype(np.float32) / 255.0

# Save resized image
cv2.imwrite(
    os.path.join(OUTPUT_PATH, "resized_image.png"),
    cv2.cvtColor(resized_image, cv2.COLOR_RGB2BGR)
)

# Save normalized image as an 8-bit PNG for viewing
normalized_display = (normalized_image * 255).astype(np.uint8)

cv2.imwrite(
    os.path.join(OUTPUT_PATH, "normalized_image.png"),
    cv2.cvtColor(normalized_display, cv2.COLOR_RGB2BGR)
)

# Display comparison
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(normalized_display)
plt.title("Resized and Normalized Image")
plt.axis("off")

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_PATH, "resizing_normalization_comparison.png"),
    dpi=300
)
plt.close()

print("Image resizing and normalization completed!")
print("Original image shape:", image.shape)
print("Resized image shape:", resized_image.shape)
print("Normalized pixel range:",
      normalized_image.min(), "to", normalized_image.max())
print("Images saved successfully in outputs folder.")

# =====================================
# NOISE REDUCTION USING GAUSSIAN BLUR
# =====================================

# Apply Gaussian Blur
denoised_image = cv2.GaussianBlur(
    resized_image,
    (5, 5),
    0
)

# Save denoised image
cv2.imwrite(
    os.path.join(OUTPUT_PATH, "denoised_image.png"),
    cv2.cvtColor(denoised_image, cv2.COLOR_RGB2BGR)
)

# Save comparison graph
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(resized_image)
plt.title("Before Noise Reduction")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(denoised_image)
plt.title("After Gaussian Blur")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_PATH, "noise_reduction_comparison.png"),
    dpi=300
)

plt.close()

print("\nNoise reduction completed successfully!")
print("Denoised image saved in outputs folder.")

# =====================================
# IMAGE SHARPENING USING LAPLACIAN
# =====================================

# Apply Laplacian filter
laplacian = cv2.Laplacian(
    resized_image,
    cv2.CV_64F
)

# Convert Laplacian result to uint8
laplacian = np.uint8(np.absolute(laplacian))

# Sharpen the image
sharpened_image = cv2.addWeighted(
    resized_image,
    1.0,
    laplacian,
    0.5,
    0
)

# Save sharpened image
cv2.imwrite(
    os.path.join(OUTPUT_PATH, "sharpened_image.png"),
    cv2.cvtColor(sharpened_image, cv2.COLOR_RGB2BGR)
)

# Display comparison
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(resized_image)
plt.title("Before Sharpening")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(sharpened_image)
plt.title("After Laplacian Sharpening")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_PATH, "sharpening_comparison.png"),
    dpi=300
)

plt.close()

print("\nImage sharpening completed successfully!")
print("Sharpened image saved in outputs folder.")
