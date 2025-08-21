"""
common
    contains common functions for the project
"""

import copy
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from ipywidgets import Output
from matplotlib.widgets import Button, CheckButtons
from PIL import Image
from scipy.ndimage import gaussian_filter


np.set_printoptions(precision=2)

dlc = dict(dlblue = '#0096ff', dlorange = '#FF9300', dldarkred='#C00000', dlmagenta='#FF40FF', dlpurple='#7030A0', dldarkblue =  '#0D5BDC', dlmedblue='#4285F4')
dlblue = '#0096ff'; dlorange = '#FF9300'; dldarkred='#C00000'; dlmagenta='#FF40FF'; dlpurple='#7030A0'; dldarkblue =  '#0D5BDC'; dlmedblue='#4285F4'
dlcolors = [dlblue, dlorange, dldarkred, dlmagenta, dlpurple]
plt.style.use('./deeplearning.mplstyle')


def sigmoid(z):
    """
    sigmoid activation function
    z: input
    returns: output of sigmoid(z)
    """
    z = np.clip( z, -500, 500 )           # protect against overflow
    return 1.0/(1.0+np.exp(-z))


def preprocess_single_image(image_path, target_size=(20,20), enhance_quality=True):
    """
    preprocess a single image to match training data format
    image_path: path to the image
    target_size: tuple of (height, width)
    enhance_quality: if True, applies quality enhancement techniques
    returns: preprocessed image as a 400-dimensional vector
    """
    # Load the image
    image = Image.open(image_path)
    
    # Convert to grayscale
    img_gray = image.convert('L')
    
    if enhance_quality:
        # Step 1: Apply slight blur to reduce noise before resizing
        from PIL import ImageFilter
        img_blurred = img_gray.filter(ImageFilter.GaussianBlur(radius=0.5))
        
        # Step 2: Enhance contrast to make digits more prominent
        from PIL import ImageEnhance
        enhancer = ImageEnhance.Contrast(img_blurred)
        img_enhanced = enhancer.enhance(1.5)  # Increase contrast by 50%
        
        # Step 3: Use higher quality resizing with intermediate steps
        # First resize to a larger intermediate size, then to final size
        intermediate_size = (target_size[0] * 3, target_size[1] * 3)  # 60x60
        img_intermediate = img_enhanced.resize(intermediate_size, Image.Resampling.LANCZOS)
        img_resized = img_intermediate.resize(target_size, Image.Resampling.LANCZOS)
    else:
        # Original simple resizing
        img_resized = img_gray.resize(target_size, Image.Resampling.LANCZOS)
    
    # Convert to numpy array
    img_array = np.array(img_resized, dtype=np.float32)
    
    # Normalize pixel values to [0, 1] range
    img_normalized = img_array / 255.0
    
    # Check if we need to invert the image
    # If the mean pixel value is > 0.5, it means the background is lighter than the digits
    # In this case, we invert to get white digits on black background
    if np.mean(img_normalized) > 0.5:
        img_normalized = 1.0 - img_normalized
    
    # Optional: Apply additional smoothing to reduce pixelation
    if enhance_quality:
        img_normalized = gaussian_filter(img_normalized, sigma=0.3)
        # Re-normalize after smoothing
        img_normalized = np.clip(img_normalized, 0, 1)
    
    # Unroll the 20x20 image into a 400-dimensional vector
    # Note: We transpose the image to match the training data format
    img_unrolled = img_normalized.T.flatten()
    
    return img_unrolled
    
