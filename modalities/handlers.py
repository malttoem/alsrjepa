import cv2
import librosa
import numpy as np

class ModalityHandler:
    @staticmethod
    def process_text(text):
        # Placeholder: tokenize and embed
        return np.random.rand(768)  # Simulação

    @staticmethod
    def process_image(image_path):
        img = cv2.imread(image_path)
        img = cv2.resize(img, (224, 224))
        return img.transpose(2, 0, 1) / 255.0  # Normalize

    @staticmethod
    def process_audio(audio_path):
        y, sr = librosa.load(audio_path)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=128)
        return mfcc.mean(axis=1)  # Average MFCC