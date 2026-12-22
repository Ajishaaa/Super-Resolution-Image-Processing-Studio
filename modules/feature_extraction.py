
import cv2
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from skimage.feature import graycomatrix, graycoprops

# Define paths
IMAGE_PATH = r"C:\Users\0210r\Downloads\DIV2K\DIV2K_train_HR\DIV2K_train_HR\0001.png"

OUTPUT_PATH = r"C:\Users\0210r\Downloads\Intelligent_Image_Processing\outputs"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# Read image
image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError("Image not found. Check IMAGE_PATH.")

# Resize image
image = cv2.resize(image, (512, 512))

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# =================================
# SHAPE FEATURE EXTRACTION
# =================================

# Apply thresholding
_, binary = cv2.threshold(
    gray, 0, 255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# Find contours
contours, hierarchy = cv2.findContours(
    binary,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# Remove very small contours
contours = [
    contour for contour in contours
    if cv2.contourArea(contour) >= 50
]

# Calculate shape features
shape_data = []

for contour in contours:
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    x, y, width, height = cv2.boundingRect(contour)

    shape_data.append({
        "Area": area,
        "Perimeter": perimeter,
        "Width": width,
        "Height": height
    })

shape_df = pd.DataFrame(shape_data)

# Save shape features
shape_df.to_csv(
    os.path.join(OUTPUT_PATH, "shape_features.csv"),
    index=False
)

# Draw contours
contour_image = image.copy()

cv2.drawContours(
    contour_image,
    contours,
    -1,
    (0, 255, 0),
    2
)

cv2.imwrite(
    os.path.join(OUTPUT_PATH, "shape_contours.png"),
    contour_image
)

print("Shape feature extraction completed!")
print("Number of contours:", len(contours))
print("Shape feature report saved successfully.")

print("\nShape Feature Statistics:")
print(shape_df.describe())

# =================================
# TEXTURE FEATURE EXTRACTION USING GLCM
# =================================

# Convert grayscale image to 8-bit
gray_8bit = gray.astype(np.uint8)

# Calculate Gray-Level Co-occurrence Matrix
glcm = graycomatrix(
    gray_8bit,
    distances=[1],
    angles=[0],
    levels=256,
    symmetric=True,
    normed=True
)

# Extract texture properties
texture_features = {
    "Contrast": graycoprops(glcm, "contrast")[0, 0],
    "Dissimilarity": graycoprops(glcm, "dissimilarity")[0, 0],
    "Homogeneity": graycoprops(glcm, "homogeneity")[0, 0],
    "Energy": graycoprops(glcm, "energy")[0, 0]
}

# Convert to DataFrame
texture_df = pd.DataFrame(
    [texture_features]
)

# Save texture features
texture_df.to_csv(
    os.path.join(OUTPUT_PATH, "texture_features.csv"),
    index=False
)

print("\nTexture feature extraction completed!")
print("\nGLCM Texture Features:")
print(texture_df)

# =================================
# COLOUR FEATURE EXTRACTION
# =================================

# Convert BGR image to RGB
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Calculate RGB channel means
red_mean = np.mean(rgb_image[:, :, 0])
green_mean = np.mean(rgb_image[:, :, 1])
blue_mean = np.mean(rgb_image[:, :, 2])

# Calculate RGB standard deviations
red_std = np.std(rgb_image[:, :, 0])
green_std = np.std(rgb_image[:, :, 1])
blue_std = np.std(rgb_image[:, :, 2])

# Store colour features
colour_features = {
    "Red_Mean": red_mean,
    "Green_Mean": green_mean,
    "Blue_Mean": blue_mean,
    "Red_Std": red_std,
    "Green_Std": green_std,
    "Blue_Std": blue_std
}

# Convert to DataFrame
colour_df = pd.DataFrame([colour_features])

# Save colour features
colour_df.to_csv(
    os.path.join(OUTPUT_PATH, "colour_features.csv"),
    index=False
)

# Generate RGB histograms
plt.figure(figsize=(10, 6))

for i, colour in enumerate(["red", "green", "blue"]):
    histogram = cv2.calcHist(
        [rgb_image],
        [i],
        None,
        [256],
        [0, 256]
    )

    plt.plot(histogram, label=colour)

plt.title("RGB Colour Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_PATH, "rgb_colour_histogram.png"),
    dpi=300
)

plt.close()

print("\nColour feature extraction completed!")
print("\nRGB Colour Features:")
print(colour_df)
print("\nColour histogram saved successfully.")
