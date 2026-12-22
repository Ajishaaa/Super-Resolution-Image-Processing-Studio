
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
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Resize for frequency analysis
gray_image = cv2.resize(gray_image, (512, 512))

# Apply 2D Fourier Transform
f_transform = np.fft.fft2(gray_image)

# Shift zero frequency to the centre
f_shift = np.fft.fftshift(f_transform)

# Calculate magnitude spectrum
magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)

# Save frequency spectrum
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(gray_image, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(magnitude_spectrum, cmap="gray")
plt.title("Fourier Transform Magnitude Spectrum")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_PATH, "fourier_transform_analysis.png"),
    dpi=300
)

plt.close()

print("Fourier Transform completed successfully!")
print("Original image shape:", gray_image.shape)
print("Frequency spectrum shape:", magnitude_spectrum.shape)
print("Magnitude spectrum saved in outputs folder.")

# ==========================================
# LOW AND HIGH FREQUENCY ANALYSIS
# ==========================================

rows, cols = gray_image.shape

# Create circular mask
crow, ccol = rows // 2, cols // 2

mask = np.zeros((rows, cols), np.uint8)

cv2.circle(mask, (ccol, crow), 30, 1, -1)

# Low-frequency components
low_frequency = f_shift * mask

# High-frequency components
high_frequency = f_shift * (1 - mask)

# Inverse Fourier Transform
low_image = np.fft.ifft2(np.fft.ifftshift(low_frequency))
high_image = np.fft.ifft2(np.fft.ifftshift(high_frequency))

low_image = np.abs(low_image)
high_image = np.abs(high_image)

# Normalize for display
low_display = cv2.normalize(
    low_image, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

high_display = cv2.normalize(
    high_image, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

# Save comparison
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(gray_image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(low_display, cmap="gray")
plt.title("Low Frequency Image")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(high_display, cmap="gray")
plt.title("High Frequency Image")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_PATH, "frequency_components_analysis.png"),
    dpi=300
)

plt.close()

print("\nLow and high frequency analysis completed!")
print("Frequency component comparison saved successfully.")
