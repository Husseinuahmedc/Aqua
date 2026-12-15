"""Luminance corrections shared by the preview and detector. Preserve the source."""
import cv2
import numpy as np

FILTERS = {
    "none": ("Natural", "Unfiltered image with detection markers"),
    "shadow": ("Shadows", "Lift dark streets, trees and roof shadows"),
    "reflection": ("Reflections", "Tone down bright water. Clipped pixels cannot be restored."),
    "contrast": ("Low contrast", "Reveal local detail in flat, hazy or muddy scenes"),
    "sharpness": ("Sharpness", "Sharpen soft edges. Check ripples and grain against the original."),
    "noise": ("Noise", "Reduce sensor noise with an edge-preserving bilateral filter"),
}

def enhance(rgb, key, strength=75):
    if key not in FILTERS:
        raise ValueError(key)
    if key == "none" or strength == 0:
        return rgb.copy()
    yuv = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    y = yuv[:, :, 0]
    if key == "sharpness":
        # Thresholded unsharp mask. Apply a shared delta to avoid chroma
        # conversion errors on flat areas and cap halos at strong edges.
        smooth = cv2.GaussianBlur(y, (0, 0), sigmaX=1.2)
        detail = cv2.subtract(y, smooth, dtype=cv2.CV_16S)
        detail = np.sign(detail) * np.clip(np.abs(detail) - 2, 0, 20)
        gain = float(np.clip(strength, 0, 100)) * 0.015
        delta = np.rint(detail * np.float32(gain)).astype(np.int16)
        return np.clip(rgb + delta[:, :, None], 0, 255).astype(np.uint8)
    if key == "contrast":
        adjusted = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(y)
    elif key == "noise":
        adjusted = cv2.bilateralFilter(y, 5, 22, 3)
    else:
        x = np.arange(256, dtype=np.float32) / 255
        if key == "shadow":
            curve = x + 0.95 * x ** 0.65 * (1 - x) ** 2
        else:
            # Smooth shoulder preserves ordering without artificial detail.
            curve = x - 0.18 * x ** 3
        adjusted = cv2.LUT(y, np.rint(255 * curve).clip(0, 255).astype(np.uint8))
    alpha = float(np.clip(strength, 0, 100)) / 100
    yuv[:, :, 0] = cv2.addWeighted(y, 1-alpha, adjusted, alpha, 0)
    return cv2.cvtColor(yuv, cv2.COLOR_YCrCb2RGB)
