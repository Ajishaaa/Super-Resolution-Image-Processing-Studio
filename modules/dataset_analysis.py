
import os

TRAIN_PATH = r"C:\Users\0210r\Downloads\DIV2K\DIV2K_train_HR"
VALID_PATH = r"C:\Users\0210r\Downloads\DIV2K\DIV2K_valid_HR"

def get_images(folder):
    image_files = []

    for root, dirs, files in os.walk(folder):
        for file in files:
            if file.lower().endswith(".png"):
                image_files.append(os.path.join(root, file))

    return sorted(image_files)


train_images = get_images(TRAIN_PATH)
valid_images = get_images(VALID_PATH)

print("\n========== DIV2K DATASET REPORT ==========")

print("\nTraining folder exists:", os.path.exists(TRAIN_PATH))
print("Validation folder exists:", os.path.exists(VALID_PATH))

print("\nTotal training images:", len(train_images))
print("Total validation images:", len(valid_images))

print("\nTotal dataset images:", len(train_images) + len(valid_images))

print("\nFirst 5 training images:")
for image in train_images[:5]:
    print(os.path.basename(image))

print("\nFirst 5 validation images:")
for image in valid_images[:5]:
    print(os.path.basename(image))

print("\n==========================================")
