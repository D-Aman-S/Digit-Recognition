import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import warnings
warnings.filterwarnings(action='ignore', category=FutureWarning)

dlc = dict(dlblue = '#0096ff', dlorange = '#FF9300', dldarkred='#C00000', dlmagenta='#FF40FF', dlpurple='#7030A0', dldarkblue =  '#0D5BDC', dlmedblue='#4285F4')
dlblue = '#0096ff'; dlorange = '#FF9300'; dldarkred='#C00000'; dlmagenta='#FF40FF'; dlpurple='#7030A0'; dldarkblue =  '#0D5BDC'; dlmedblue='#4285F4'
dlcolors = [dlblue, dlorange, dldarkred, dlmagenta, dlpurple]
plt.style.use('./deeplearning.mplstyle')

def load_data():
    X = np.load("data/X.npy")
    y = np.load("data/y.npy")
    return X, y

def visualize_data(X, y):
    m,n = X.shape
    fig, ax = plt.subplots(8,8, figsize=(6,6))
    fig.tight_layout(pad = 0.2, rect = [0, 0.03, 1, 0.91])
    hide_defaults(fig)

    for i, ax in enumerate(ax.flat):

        randidx =  np.random.randint(m)

        X_random_reshaped = X[randidx].reshape((20,20)).T

        ax.imshow(X_random_reshaped, cmap=plt.cm.gray)

        ax.set_title(y[randidx,0])
        ax.set_axis_off()

        fig.suptitle("Label, Image", fontsize=14)

    plt.show()

def plot_loss(history):
    fig, ax = plt.subplots(1,1, figsize=(8,5))
    hide_defaults(fig)

    print("Training loss:", history.history['loss'])
    
    # Plot training loss
    ax.plot(history.history['loss'], label='Training Loss', color='blue')
    
    # Plot validation loss if it exists
    if 'val_loss' in history.history:
        print("Validation loss:", history.history['val_loss'])
        ax.plot(history.history['val_loss'], label='Validation Loss', color='red')

    ax.set_ylim([0, 2.0])
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(True)
    ax.set_title('Training & Validation Loss')

    plt.show()

def plot_training_history(history):
    """Plot comprehensive training history with loss and accuracy"""
    # Check what metrics are available
    metrics = list(history.history.keys())
    has_val = any('val_' in metric for metric in metrics)
    has_accuracy = 'accuracy' in metrics
    
    if has_accuracy:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(8, 5))
        ax2 = None
    
    hide_defaults(fig)
    
    # Plot Loss
    ax1.plot(history.history['loss'], label='Training Loss', color='blue', linewidth=2)
    if has_val and 'val_loss' in history.history:
        ax1.plot(history.history['val_loss'], label='Validation Loss', color='red', linewidth=2)
    
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot Accuracy (if available)
    if has_accuracy and ax2 is not None:
        ax2.plot(history.history['accuracy'], label='Training Accuracy', color='blue', linewidth=2)
        if has_val and 'val_accuracy' in history.history:
            ax2.plot(history.history['val_accuracy'], label='Validation Accuracy', color='red', linewidth=2)
        
        ax2.set_title('Model Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Print final metrics
    print(f"\nFinal Training Loss: {history.history['loss'][-1]:.4f}")
    if has_val and 'val_loss' in history.history:
        print(f"Final Validation Loss: {history.history['val_loss'][-1]:.4f}")
    
    if has_accuracy:
        print(f"Final Training Accuracy: {history.history['accuracy'][-1]:.4f}")
        if has_val and 'val_accuracy' in history.history:
            print(f"Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")

def plot_act_trio():
    X = np.linspace(-5, 5, 100)
    fig, ax = plt.subplots(1, 3, figsize=(6,2))

    hide_defaults(fig)
    ax[0].plot(X, tf.keras.activations.linear(X))
    ax[0].axvline(0,lw=0.3,c="black")
    ax[0].axhline(0,lw=0.3,c="black")
    ax[0].set_title("Linear")

    ax[1].plot(X, tf.keras.activations.relu(X))
    ax[1].axvline(0,lw=0.3,c="black")
    ax[1].axhline(0,lw=0.3,c="black")
    ax[1].set_title("ReLU")

    ax[2].plot(X, tf.keras.activations.sigmoid(X))
    ax[2].axvline(0,lw=0.3,c="black")
    ax[2].axhline(0,lw=0.3,c="black")
    ax[2].set_title("Sigmoid")
    

    plt.show()

def preprocess_training_data(X, enhance_quality=True):
    """
    Preprocess training data consistently with inference preprocessing
    X: training data array of shape (m, 400)
    enhance_quality: if True, applies quality enhancement techniques
    returns: preprocessed training data
    """
    X_processed = np.zeros_like(X, dtype=np.float32)
    
    for i in range(X.shape[0]):
        # Reshape to 20x20 image
        img = X[i].reshape(20, 20).T
        
        if enhance_quality:
            # Apply the same enhancement as inference
            from scipy.ndimage import gaussian_filter
            img = gaussian_filter(img, sigma=0.3)
            img = np.clip(img, 0, 1)
        
        # Normalize to [0, 1] range
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        
        # Reshape back to 400-dimensional vector
        X_processed[i] = img.T.flatten()
    
    return X_processed

def augment_training_data(X, y, augmentation_factor=2):
    """
    Augment training data with slight variations to improve model robustness
    """
    from scipy.ndimage import rotate, zoom, shift
    import random
    
    X_augmented = []
    y_augmented = []
    
    for i in range(len(X)):
        # Add original data
        X_augmented.append(X[i])
        y_augmented.append(y[i])
        
        # Create augmented versions
        for _ in range(augmentation_factor - 1):
            img = X[i].reshape(20, 20).T
            
            # Apply augmentation while maintaining 20x20 shape
            img_aug = img.copy()
            
            # Random rotation (-10 to 10 degrees)
            angle = random.uniform(-10, 10)
            img_aug = rotate(img_aug, angle, reshape=False, mode='nearest')
            
            # Random shift (small shifts to avoid edge issues)
            shift_x = random.uniform(-1, 1)
            shift_y = random.uniform(-1, 1)
            img_aug = shift(img_aug, (shift_y, shift_x), mode='nearest')
            
            # Add noise
            noise = np.random.normal(0, 0.02, img_aug.shape)
            img_aug = np.clip(img_aug + noise, 0, 1)
            
            # Ensure the image stays 20x20 and flatten
            img_flat = img_aug.T.flatten()
            
            X_augmented.append(img_flat)
            y_augmented.append(y[i])
    
    return np.array(X_augmented), np.array(y_augmented)


def hide_defaults(fig):
    fig.canvas.toolbar_visible = False
    fig.canvas.header_visible = False
    fig.canvas.footer_visible = False
