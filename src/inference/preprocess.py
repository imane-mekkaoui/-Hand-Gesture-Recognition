"""Preprocessing for uint8 RGB images."""
import cv2
import numpy as np


def resize(rgb):
    h, w = rgb.shape[:2]
    if w <= 320:
        return rgb
    return cv2.resize(rgb, (320, max(1, h * 320 // w)), interpolation=cv2.INTER_AREA)


def process(rgb, restore=False, clahe=False, length=7, angle=0):
    rgb = resize(rgb)
    if not (restore or clahe):
        return rgb
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    light = lab[:, :, 0].copy()
    if restore:
        if length < 3 or length % 2 == 0:
            raise ValueError("Odd PSF length >= 3 required")
        r = length // 2
        dx, dy = np.rint(r * np.array([np.cos(np.deg2rad(angle)),
                                       np.sin(np.deg2rad(angle))])).astype(int)
        psf = np.zeros((length, length), np.float32)
        cv2.line(psf, (r-dx, r-dy), (r+dx, r+dy), 1)
        psf /= psf.sum()
        # Symmetric motion kernel. Zero extension gives a self-adjoint operator.
        def blur(x):
            return cv2.filter2D(x, -1, psf, borderType=cv2.BORDER_CONSTANT)

        y = np.pad(light.astype(np.float32), r, mode="reflect")
        x = y.copy()
        for _ in range(5):
            x = np.clip(x + 0.9 * blur(y - blur(x)), 0, 255)
        light = np.rint(x[r:-r, r:-r]).astype(np.uint8)
    if clahe:
        light = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(light)
    lab[:, :, 0] = light
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
