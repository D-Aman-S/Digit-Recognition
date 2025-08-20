#imports
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.activations import linear, relu, sigmoid
from tensorflow.keras.optimizers import Adam

import matplotlib.pyplot as plt
np.set_printoptions(precision=2)
from utils import *
from utils import autils

#load the dataset
X, y = autils.load_data()


fig, ax = plt.subplots(1, 1, figsize=(6,4))

a = [1,2,3,4,5, 2, 0 ,2, 1, 0]

ax.plot(a)

plt.show()