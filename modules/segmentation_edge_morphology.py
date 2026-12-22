
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Define paths
IMAGE_PATH = r"C:\Users\0210r\Downloads\DIV2K\DIV2K_train_HR\DIV2K_train_HR\0001.png"

OUTPUT_PATH = r"C:\Users\0210r\Downloads\Intelligent_Image_Processing\outputs"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# Read image
image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError("Image not found. Check IMAGE_PATH.")

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Resize image
gray = cv2.resize(gray, (512, 512))

# =================================
# IMAGE SEGMENTATION USING OTSU
# =================================

threshold_value, segmented_image = cv2.threshold(
    gray,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# Save segmented image
cv2.imwrite(
    os.path.join(OUTPUT_PATH, "segmented_image.png"),
    segmented_image
)

# Display comparison
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(segmented_image, cmap="gray")
plt.title("Otsu Segmentation")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_PATH, "segmentation_comparison.png"),
    dpi=300
)

plt.close()

print("Image segmentation completed successfully!")
print("Otsu threshold value:", threshold_value)
print("Segmented image saved in outputs folder.")

# =================================
# EDGE DETECTION USING CANNY
# =================================

edges = cv2.Canny(
    gray,
    100,
    200
)

# Save edge image
cv2.imwrite(
    os.path.join(OUTPUT_PATH, "canny_edge_image.png"),
    edges
)

# Display comparison
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(edges, cmap="gray")
plt.title("Canny Edge Detection")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_PATH, "edge_detection_comparison.png"),
    dpi=300
)

plt.close()

print("\nCanny edge detection completed successfully!")
print("Edge image saved in outputs folder.")

# =================================
# MORPHOLOGICAL OPERATIONS
# =================================

# Create a 5x5 kernel
kernel = np.ones((5, 5), np.uint8)

# Apply erosion
erosion = cv2.erode(
    segmented_image,
    kernel,
    iterations=1
)

# Apply dilation
dilation = cv2.dilate(
    segmented_image,
    kernel,
    iterations=1
)

# Save images
cv2.imwrite(
    os.path.join(OUTPUT_PATH, "erosion_image.png"),
    erosion
)

cv2.imwrite(
    os.path.join(OUTPUT_PATH, "dilation_image.png"),
    dilation
)

# Display comparison
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(segmented_image, cmap="gray")
plt.title("Original Segmented Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(erosion, cmap="gray")
plt.title("Erosion")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(dilation, cmap="gray")
plt.title("Dilation")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_PATH, "morphological_operations.png"),
    dpi=300
)

plt.close()

print("\nMorphological operations completed successfully!")
print("Erosion and dilation images saved in outputs folder.")
