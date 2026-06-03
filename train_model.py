import os
import cv2
import pickle
import numpy as np

from skimage.feature import hog

from sklearn.svm import LinearSVC, SVC

from sklearn.model_selection import train_test_split

from sklearn.metrics import accuracy_score


def grayscale(img):
    b = img[:, :, 0]
    g = img[:, :, 1]
    r = img[:, :, 2]
    gray = 0.114 * b + 0.587 * g + 0.299 * r
    return gray.astype(np.uint8)


def gaussian_blur_3x3(img):
    padded = np.pad(img.astype(np.float32), 1, mode='edge')
    out = (
        padded[:-2, :-2] * 1 + padded[:-2, 1:-1] * 2 + padded[:-2, 2:] * 1 +
        padded[1:-1, :-2] * 2 + padded[1:-1, 1:-1] * 4 + padded[1:-1, 2:] * 2 +
        padded[2:, :-2] * 1 + padded[2:, 1:-1] * 2 + padded[2:, 2:] * 1
    ) / 16.0
    return out.astype(np.uint8)


def equalize_hist(img):
    hist, bins = np.histogram(img.flatten(), 256, [0, 256])
    cdf = hist.cumsum()
    cdf_min = cdf[cdf > 0][0] if len(cdf[cdf > 0]) > 0 else 0
    total_pixels = img.size
    if total_pixels == cdf_min:
        return img.copy()
    cdf_m = np.ma.masked_equal(cdf, 0)
    cdf_m = (cdf_m - cdf_min) * 255 / (total_pixels - cdf_min)
    cdf_final = np.ma.filled(cdf_m, 0).astype(np.uint8)
    return cdf_final[img]


X = []

y = []

folders = {

    "dataset/kosong": 0,
    "dataset/isi": 1

}

for folder, label in folders.items():

    files = os.listdir(folder)

    for file in files:

        path = os.path.join(
            folder,
            file
        )

        image = cv2.imread(
            path
        )

        if image is None:
            continue

        image = cv2.resize(
            image,
            (64,64)
        )

        image = grayscale(image)

        image = gaussian_blur_3x3(image)

        image = equalize_hist(image)

        image = image / 255.0

        features = hog(
            image,
            orientations=9,
            pixels_per_cell=(8,8),
            cells_per_block=(2,2),
            visualize=False
        )

        X.append(features)

        y.append(label)

X = np.array(X)

y = np.array(y)

print("Total Data:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


model_linear = LinearSVC(max_iter=10000, random_state=42)
model_linear.fit(
    X_train,
    y_train
)
pred_linear = model_linear.predict(
    X_test
)
acc_linear = accuracy_score(
    y_test,
    pred_linear
)

model_rbf = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
model_rbf.fit(
    X_train,
    y_train
)
pred_rbf = model_rbf.predict(
    X_test
)
acc_rbf = accuracy_score(
    y_test,
    pred_rbf
)

print(f"Akurasi LinearSVC (Lama): {acc_linear*100:.2f}%")
print(f"Akurasi RBF SVM (Baru): {acc_rbf*100:.2f}%")

# Simpan model terbaik ke mobil.p
if acc_rbf > acc_linear:
    print("Memilih model RBF SVM karena akurasinya lebih tinggi.")
    best_model = model_rbf
else:
    print("Memilih model LinearSVC karena akurasinya lebih tinggi.")
    best_model = model_linear

pickle.dump(
    best_model,
    open("mobil.p", "wb")
)

print("mobil.p berhasil dibuat dengan model terbaik")