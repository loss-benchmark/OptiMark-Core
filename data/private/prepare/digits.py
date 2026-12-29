"""Optical Recognition of Handwritten Digits (test part)

License: CC BY 4.0
Source: scikit-learn load_digits, doi:10.24432/C50P49 (Alpaydin and Kaynak 1998)
Size: 1 797 grayscale images 8x8, 10 classes

One mean and one standard deviation are used for all pixels.
"""

from sklearn.datasets import load_digits


def prepare(cache):
    digits = load_digits()
    X = digits.data
    return (X - X.mean()) / X.std(), digits.target
