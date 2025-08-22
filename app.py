import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import io
import base64
from streamlit_drawable_canvas import st_canvas
import utils.common as common
from utils.autils import dlc
import matplotlib.pyplot as plt
plt.style.use('./deeplearning.mplstyle')


# Page configuration
st.set_page_config(
    page_title="Digit Recognition App",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded"

)



# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin-bottom: 1rem;
    }
    .prediction-box h2 {
        text-align: center;
        color: #1f77b4;
    }
    .confidence-bar {
        background-color: #e0e0e0;
        border-radius: 10px;
        padding: 0.5rem;
        margin: 0.5rem 0;
    }
    .upload-section {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border: 2px dashed #dee2e6;
    }
</style>
""", unsafe_allow_html=True)

hide_streamlit_style = """
<style>
    #root > div:nth-child(1) > div > div > div > div > section > div {padding-top: 0rem;}
</style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

st.markdown("""
    <style>
        .reportview-container {
            margin-top: -2em;
        }
        #MainMenu {visibility: hidden;}
        .stDeployButton {display:none;}
        footer {visibility: hidden;}
        #stDecoration {display:none;}
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained model (cached for performance)"""
    try:
        model = tf.keras.models.load_model("models/best_model.keras")
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def preprocess_canvas_image(image_data):
    """Preprocess canvas image for model prediction"""
    if image_data is None:
        return None
    
    # Convert to PIL Image
    image = Image.fromarray(image_data)
    
    # Convert to grayscale
    image_gray = image.convert('L')
    
    # Resize to 20x20 (matching your model's expected input)
    image_resized = image_gray.resize((20, 20), Image.Resampling.LANCZOS)
    
    # Convert to numpy array and normalize
    image_array = np.array(image_resized, dtype=np.float32) / 255.0
    
    # Invert if needed (white digits on black background)
    if np.mean(image_array) > 0.5:
        image_array = 1.0 - image_array
    
    # Reshape to match model input (400 features)
    image_reshaped = image_array.T.flatten()
    
    return image_reshaped.reshape(1, -1)

def preprocess_uploaded_image(uploaded_file):
    """Preprocess uploaded image using your existing function"""
    try:
        # Save uploaded file temporarily
        image = Image.open(uploaded_file)
        
        # Use your existing preprocessing function
        processed_image = common.preprocess_single_image(uploaded_file)
        return processed_image.reshape(1, -1)
    except Exception as e:
        st.error(f"Error processing uploaded image: {e}")
        return None

def predict_digit(model, image_data):
    """Make prediction and return results"""
    if model is None or image_data is None:
        return None, None
    
    try:
        # Make prediction
        prediction = model.predict(image_data, verbose=0)
        
        # Get predicted digit and confidence
        predicted_digit = np.argmax(prediction[0])
        confidence = np.max(prediction[0])
        
        return predicted_digit, prediction[0]
    except Exception as e:
        st.error(f"Error making prediction: {e}")
        return None, None

def display_prediction(digit, confidence_scores):
    """Display prediction results"""
    if digit is None:
        return
    
    st.markdown(f"""
    <div class="prediction-box">
        <h2>Prediction: <br> <span style="color: #1f77b4; font-size: 3rem; width: 100%;">{digit}</span></h2>
    </div>
    """, unsafe_allow_html=True)
    

def main():
    # Header
    st.markdown('<h1 class="main-header">🔢 Digit Recognition App</h1>', unsafe_allow_html=True)
    
    # Load model
    model = load_model()
    if model is None:
        st.error("Failed to load model. Please check if the model file exists.")
        return
    
    # Sidebar
    st.sidebar.title("🎨 Drawing Options")
    stroke_width = st.sidebar.slider("Stroke Width", 1, 50, 20)
    stroke_color = st.sidebar.color_picker("Stroke Color", "#000000")
    bg_color = st.sidebar.color_picker("Background Color", "#FFFFFF")
    
    # Main content
    tab1, tab2 = st.tabs(["🎨 Draw Digit", "📁 Upload Image"])
    
    with tab1:
        canvas_data = st.empty()
        st.subheader("Draw a digit (0-9)")
        
        col1, col2 = st.columns(2)

        with col1:
        # Create drawing canvas
            canvas_data = st_canvas(
                stroke_width=stroke_width,
                stroke_color=stroke_color,
                background_color=bg_color,
                height=300,
                width=300,
                drawing_mode="freedraw",
                key="canvas",
                display_toolbar=True
            )
        with col2:
        # Process drawing and make prediction
            if canvas_data.image_data is not None:
                # Check if there's any drawing
                if np.any(canvas_data.image_data[:, :, 3] > 0):  # Check alpha channel
                    # Preprocess the drawn image
                    processed_image = preprocess_canvas_image(canvas_data.image_data)
                    
                    if processed_image is not None:
                        # Make prediction
                        predicted_digit, confidence_scores = predict_digit(model, processed_image)
                        
                        if predicted_digit is not None:
                            display_prediction(predicted_digit, confidence_scores)
                            
                            # Show processed image
                            fig, ax = plt.subplots(1, 1, figsize=(2, 2))
                            ax.imshow(processed_image.reshape(20, 20).T, cmap='gray')
                            ax.set_title("Processed Image Input", fontsize=8)
                            ax.axis('off')
                            st.pyplot(fig)
                else:
                    st.info("Draw a digit to see the prediction!")
        
    with tab2:
        st.subheader("Upload an image of a digit")
        
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['png', 'jpg', 'jpeg'],
            help="Upload an image containing a single digit (0-9)"
        )
        
        if uploaded_file is not None:
            # Display original image
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Original Image")
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Process and predict
            processed_image = preprocess_uploaded_image(uploaded_file)
            
            if processed_image is not None:
                predicted_digit, confidence_scores = predict_digit(model, processed_image)
                
                if predicted_digit is not None:
                    with col2:
                        st.subheader("Processed Image")
                        fig, ax = plt.subplots(1, 1, figsize=(4, 4))
                        ax.imshow(processed_image.reshape(20, 20).T, cmap='gray')
                        ax.set_title("Input to Model")
                        ax.axis('off')
                        st.pyplot(fig)
                    
                    # Display prediction
                    display_prediction(predicted_digit, confidence_scores)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
        <p>Built with Streamlit • Powered by TensorFlow • Digit Recognition Model</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()