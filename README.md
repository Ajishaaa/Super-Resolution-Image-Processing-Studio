# Super Resolution Image Processing Studio

## Project Overview

Super Resolution Image Processing Studio is an AI-based image processing application developed to enhance low-resolution images and analyze image quality using traditional image processing techniques and a pretrained deep learning model.

The project uses the DIV2K image dataset and compares three image upscaling methods: Bicubic, Lanczos, and Enhanced Deep Super-Resolution (EDSR).

## Key Features

- Image dataset exploration and quality analysis.
- Image preprocessing, resizing, normalization, denoising, and sharpening.
- Frequency-domain analysis using Fourier Transform.
- Image segmentation using Otsu thresholding.
- Edge detection using Canny.
- Morphological operations including erosion and dilation.
- Shape, texture, and colour feature extraction.
- Image enhancement using Bicubic and Lanczos interpolation.
- Deep learning-based super-resolution using pretrained EDSR x4.
- Image quality evaluation using PSNR, SSIM, and MSE.
- Processing-time comparison.
- Interactive Streamlit dashboard.
- CSV results and analysis visualizations.

## Dataset

**Dataset:** DIV2K

- Training images: 800
- Validation images: 100
- Total images: 900

The DIV2K dataset is not included in this repository because of its large size.

## Super-Resolution Methods

1. Bicubic Interpolation
2. Lanczos Interpolation
3. Enhanced Deep Super-Resolution (EDSR x4) using a pretrained model.

## Evaluation Metrics

- **PSNR:** Measures reconstructed image quality.
- **SSIM:** Measures structural similarity between images.
- **MSE:** Measures the average squared difference between image pixels.
- **Processing Time:** Measures the time required by each method.

## Experimental Results

The following results were obtained using one DIV2K validation image (`0801.png`) as a test example.

| Method | PSNR | SSIM | MSE |
|---|---:|---:|---:|
| Bicubic | 27.824783 | 0.814420 | 107.300570 |
| Lanczos | 27.963079 | 0.821023 | 103.937535 |
| EDSR | 28.447918 | 0.832327 | 92.958376 |

EDSR achieved the highest PSNR and SSIM and the lowest MSE in this experiment. These results represent one test image, not the entire dataset. Processing time may vary depending on the computer.

## Technologies Used

- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-image
- Streamlit
- Pillow
- Pretrained EDSR model

## Project Structure

```text
Super-Resolution-Image-Processing-Studio/
│
├── app.py
├── requirements.txt
├── .gitignore
│
├── models/
│   └── EDSR_x4.pb
│
├── modules/
│   ├── dataset_analysis.py
│   ├── image_quality_analysis.py
│   ├── image_preprocessing.py
│   ├── frequency_domain_analysis.py
│   ├── segmentation_edge_morphology.py
│   ├── feature_extraction.py
│   └── super_resolution_analysis.py
│
└── outputs/
    ├── Analysis plots
    ├── Feature reports
    └── Evaluation results
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/Ajishaaa/Super-Resolution-Image-Processing-Studio.git
```

### 2. Open the project folder

```bash
cd Super-Resolution-Image-Processing-Studio
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
python -m streamlit run app.py
```

The dashboard will open in your browser.

## Intelligent Analytics

The project extracts and presents shape, texture, and colour features from images. These features support image analysis and comparison. This project does not claim to train a separate image classification model.

## Conclusion

The project demonstrates how traditional image processing techniques and pretrained deep learning models can be integrated into an interactive image enhancement and analysis application. The comparison of Bicubic, Lanczos, and EDSR provides an experimental understanding of different super-resolution approaches.

## Author

MSc Data Science Mini Project
