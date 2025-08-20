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
    fig, ax = plt.subplots(1,1, figsize=(6,4))
    hide_defaults(fig)

    print(history.history['loss'])

    ax.plot(history.history['loss'], label = 'loss')

    ax.set_ylim([0, 2.0])
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(True)

    plt.show()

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


def hide_defaults(fig):
    fig.canvas.toolbar_visible = False
    fig.canvas.header_visible = False
    fig.canvas.footer_visible = False
