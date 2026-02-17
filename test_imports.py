import numpy as np
import pandas as pd
import tensorflow as tf
import xgboost
import lightgbm
import shap
import librosa
import cv2

print("TensorFlow version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices("GPU"))
print("All libraries imported successfully ✅")