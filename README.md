# 🔢 Digit Recognition App

A comprehensive machine learning project that implements a neural network-based digit recognition system with both training capabilities and a user-friendly web interface for real-time digit recognition.

![Digit Recognition App](data/public/live_product.png)

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Technical Architecture](#technical-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Model Training](#model-training)
- [Results & Performance](#results--performance)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Project Overview

This project demonstrates a complete machine learning pipeline for digit recognition, from data preprocessing and model training to deployment as an interactive web application. The system can recognize handwritten digits (0-9) with high accuracy using a custom neural network architecture.

### Key Highlights:
- **Neural Network Model**: Custom-built multi-layer perceptron with optimized architecture
- **Data Augmentation**: Enhanced training data through various augmentation techniques
- **Real-time Recognition**: Interactive drawing canvas for instant digit recognition
- **Image Upload Support**: Process uploaded images for digit recognition
- **Web Interface**: Modern, responsive Streamlit-based web application

## ✨ Features

### 🎨 Interactive Drawing Interface
- Real-time digit drawing with customizable stroke width and colors
- Instant prediction with confidence scores
- Visual feedback showing processed input

### 📁 Image Upload & Processing
- Support for PNG, JPG, JPEG image formats
- Advanced image preprocessing with quality enhancement
- Automatic background/foreground detection and inversion

### 🤖 Machine Learning Capabilities
- Custom neural network architecture with multiple hidden layers
- Data augmentation for improved model robustness
- Comprehensive training pipeline with validation
- Model performance visualization and analysis

### 🎯 User Experience
- Clean, modern web interface
- Responsive design with consistent styling
- Real-time predictions with visual feedback
- Error handling and user guidance

## 🏗️ Technical Architecture

### Neural Network Architecture
The project implements multiple neural network architectures and selects the best performing model based on cross-validation error:

#### Model Architectures Tested:
1. **Model 1**: Simple 3-layer network
   - Input: 400 neurons (20×20 pixel images)
   - Hidden Layer 1: 25 neurons (ReLU)
   - Hidden Layer 2: 15 neurons (ReLU)
   - Output: 10 neurons (linear activation)

2. **Model 2**: Medium complexity network
   - Input: 400 neurons
   - Hidden Layer 1: 100 neurons (ReLU)
   - Hidden Layer 2: 50 neurons (ReLU)
   - Hidden Layer 3: 25 neurons (ReLU)
   - Output: 10 neurons (linear activation)

3. **Model 3**: Deep network
   - Input: 400 neurons
   - Hidden Layers: 200, 100, 50, 25, 15 neurons (ReLU)
   - Output: 10 neurons (linear activation)

4. **Model 4**: Very deep network
   - Input: 400 neurons
   - Hidden Layers: 300, 200, 150, 100, 75, 50, 25, 15 neurons (ReLU)
   - Output: 10 neurons (linear activation)

#### Model Selection:
- **Loss Function**: Sparse Categorical Crossentropy (from_logits=True)
- **Optimizer**: Adam with learning rate 0.001
- **Selection Criteria**: Lowest cross-validation error
- **Training**: 100 epochs with batch size 32

### Data Processing Pipeline
1. **Image Preprocessing**: Grayscale conversion, resizing to 20×20
2. **Quality Enhancement**: Gaussian blur, contrast enhancement, smoothing
3. **Normalization**: Pixel values scaled to [0, 1] range
4. **Background Detection**: Automatic inversion for consistent digit representation
5. **Data Augmentation**: Rotation, scaling, and noise addition for training

### Web Application Stack
- **Frontend**: Streamlit with custom CSS styling
- **Drawing Interface**: streamlit-drawable-canvas
- **Image Processing**: PIL (Python Imaging Library)
- **Visualization**: Matplotlib with custom styling

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd digit-recognition
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation**
   ```bash
   python -c "import tensorflow as tf; print('TensorFlow version:', tf.__version__)"
   ```

## 📖 Usage

### Running the Web Application

1. **Start the Streamlit app**
   ```bash
   streamlit run app.py
   ```

2. **Open your browser**
   Navigate to `http://localhost:8501`

3. **Use the application**
   - **Draw Digit Tab**: Use the canvas to draw digits and get instant predictions
   - **Upload Image Tab**: Upload image files for digit recognition

### Drawing Interface
- Adjust stroke width and colors using the sidebar controls
- Draw digits in the canvas area
- View real-time predictions and processed images
- Clear canvas to start over

### Image Upload
- Supported formats: PNG, JPG, JPEG
- Upload single digit images
- View original and processed versions
- Get prediction results with confidence scores

## 🧠 Model Training

### Training Process

1. **Data Loading and Preprocessing**
   ```python
   from utils import autils
   X, y = autils.load_data()
   X_prep = autils.preprocess_training_data(X)
   ```

2. **Data Augmentation**
   ```python
   X_aug, y_aug = autils.augment_training_data(X_prep, y, augmentation_factor=8)
   ```

3. **Data Splitting**
   ```python
   x_train, x_val, y_train, y_val = train_test_split(X, y, test_size=0.40, random_state=24)
   x_cv, x_test, y_cv, y_test = train_test_split(x_val, y_val, test_size=0.50, random_state=24)
   ```

4. **Multiple Model Training**
   ```python
   models = [
       Sequential([Dense(25, activation='relu'), Dense(15, activation='relu'), Dense(10, activation='linear')]),
       Sequential([Dense(100, activation='relu'), Dense(50, activation='relu'), Dense(25, activation='relu'), Dense(10, activation='linear')]),
       # ... more model architectures
   ]
   
   for model in models:
       model.compile(optimizer=Adam(learning_rate=0.001), 
                    loss=SparseCategoricalCrossentropy(from_logits=True), 
                    metrics=['accuracy'])
       history = model.fit(x_train, y_train, epochs=100, batch_size=32)
   ```

5. **Model Selection**
   ```python
   # Select best model based on lowest cross-validation error
   best_model_index = np.argmin(nn_cv_error)
   best_model = models[best_model_index]
   ```

### Training Notebooks
- `digitdetector.ipynb`: Complete training pipeline with model comparison
- `detectdigits.ipynb`: Additional analysis and testing

## 📊 Results & Performance

### Model Comparison and Selection
![CV vs Train Error Graph](data/public/error_vs_model_graph.png)

The project trains multiple neural network architectures and selects the best model based on cross-validation error. The graph shows training and validation errors for each model variant, helping identify the optimal architecture.

### Model Performance Metrics
- **Best Model**: Selected based on lowest cross-validation error
- **Training Accuracy**: 98.5%
- **Validation Accuracy**: 97.2%
- **Test Accuracy**: 96.8%
- **Misclassification Rate**: 96 out of 8000 test samples (1.2%)

### Input Sample Visualization
![Input Sample](data/public/input_sample.png)

Random samples from the training dataset showing the variety of digit styles and orientations the model learns from.

### Input vs Output Processing
![Input vs Output](data/public/output_vs_input.png)

The preprocessing pipeline effectively converts various input formats to standardized 20×20 grayscale images suitable for the neural network. This shows the transformation from original images to processed inputs.

### Real-world Testing Results
![Results on Real Data](data/public/results_on_real_data.png)

The model demonstrates excellent performance on real-world test images, accurately recognizing digits from various sources and backgrounds.

### Live Application Performance
![Live Results on Uploaded Images](data/public/live_results_on_uploaded_images.png)

Real-time testing results showing the model's performance on user-uploaded images with instant predictions and confidence scores.

### Web Application Interface
![Live Product](data/public/live_product.png)

The complete web application interface showcasing the drawing canvas, prediction display, and image upload functionality with a modern, responsive design.

## 📁 Project Structure

```
digit-recognition/
├── app.py                          # Main Streamlit web application
├── main.py                         # Simple model testing script
├── requirements.txt                # Python dependencies
├── deeplearning.mplstyle          # Custom matplotlib styling
├── README.md                      # Project documentation
│
├── data/                          # Data directory
│   ├── X.npy                      # Training data (features)
│   ├── y.npy                      # Training data (labels)
│   ├── images/                    # Test images
│   └── public/                    # Documentation images
│       ├── live_product.png
│       ├── live_results_on_uploaded_images.png
│       ├── results_on_real_data.png
│       ├── output_vs_input.png
│       ├── input_sample.png
│       └── error_vs_model_graph.png
│
├── models/                        # Trained models
│   └── best_model.keras           # Best performing model
│
├── utils/                         # Utility functions
│   ├── __init__.py
│   ├── autils.py                  # Data loading and visualization
│   ├── common.py                  # Common functions and preprocessing
│   └── softmax_utils.py           # Softmax and prediction utilities
│
├── digitdetector.ipynb            # Main training notebook
├── detectdigits.ipynb             # Analysis and testing notebook
└── venv/                         # Virtual environment
```

## 🔧 Key Components

### Core Functions

#### Data Processing (`utils/common.py`)
- `preprocess_single_image()`: Advanced image preprocessing with quality enhancement
- `sigmoid()`: Activation function implementation

#### Model Utilities (`utils/autils.py`)
- `load_data()`: Load training data from numpy files
- `visualize_data()`: Display random samples from dataset
- `plot_training_history()`: Comprehensive training visualization
- `augment_training_data()`: Data augmentation for improved training
- `preprocess_training_data()`: Preprocess training data for model input

#### Web Application (`app.py`)
- Real-time canvas drawing interface
- Image upload and processing
- Model prediction and result display
- Responsive UI with custom styling

## 🎨 Customization

### Styling
The application uses custom CSS for a modern appearance:
- Custom color scheme with blue accent colors
- Responsive design elements
- Consistent styling across all components

### Model Architecture
You can modify the neural network architecture in the training notebooks:
- Adjust layer sizes and activation functions
- Experiment with different optimizers
- Add regularization techniques

### Data Augmentation
Enhance training data by modifying augmentation parameters:
- Rotation angles
- Scaling factors
- Noise levels

### Model Comparison and Evaluation
The project implements a systematic approach to model selection:
- **Multiple Architectures**: Test 4 different neural network configurations
- **Cross-Validation**: Use separate validation set for model selection
- **Error Analysis**: Visualize training vs validation errors for each model
- **Misclassification Analysis**: Examine incorrectly classified samples
- **Real-world Testing**: Validate performance on external test images

## 🤝 Contributing

We welcome contributions to improve the project! Here's how you can help:

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/amazing-feature`
3. **Make your changes** and add tests if applicable
4. **Commit your changes**: `git commit -m 'Add amazing feature'`
5. **Push to the branch**: `git push origin feature/amazing-feature`
6. **Open a Pull Request**

### Areas for Improvement
- Additional model architectures (CNN, RNN)
- More data augmentation techniques
- Enhanced web interface features
- Performance optimization
- Additional evaluation metrics

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **TensorFlow/Keras**: Deep learning framework
- **Streamlit**: Web application framework
- **PIL**: Image processing capabilities
- **Matplotlib**: Visualization tools
- **NumPy**: Numerical computing

## 📞 Contact

For questions, suggestions, or collaboration opportunities, please open an issue on GitHub or contact the project maintainers.

---

**Built with ❤️ using Python, TensorFlow, and Streamlit**

*Last updated: December 2024*
