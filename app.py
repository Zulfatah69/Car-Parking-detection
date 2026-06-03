from flask import Flask, render_template, request
import os
import cv2
import pickle
import numpy as np
import base64
from skimage.feature import hog

app = Flask(__name__)

MODEL = pickle.load(open("mobil.p", "rb"))

masks = {}
for i in range(1, 8):
    mask = cv2.imread(f"masks/Mask{i}.png", 0)
    if mask is not None:
        masks[str(i)] = mask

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
    hist, bins = np.histogram(img.flatten(), 256, [0, 256])#Mengubah gambar 2D menjadi 1D.
    cdf = hist.cumsum() #penjumlahan histogram secara bertahap.
    cdf_min = cdf[cdf > 0][0] if len(cdf[cdf > 0]) > 0 else 0 #mencari nilai pertama pada CDF yang bukan 0.
    total_pixels = img.size
    if total_pixels == cdf_min:
        return img.copy()
    cdf_m = np.ma.masked_equal(cdf, 0)
    cdf_m = (cdf_m - cdf_min) * 255 / (total_pixels - cdf_min)
    cdf_final = np.ma.filled(cdf_m, 0).astype(np.uint8)
    return cdf_final[img]


def empty_or_not(img):
    img = cv2.resize(img, (64, 64))
    img = grayscale(img)
    img = gaussian_blur_3x3(img)
    img = equalize_hist(img)
    img = img / 255.0

    features = hog(
        img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=False
    )

    pred = MODEL.predict([features])
    return pred[0] == 0


@app.route('/', methods=['GET', 'POST'])
def index():
    image_file = None
    kosong = 0
    terisi = 0

    if request.method == 'POST':
        file = request.files['image']
        if file:
            filename = file.filename
            prefix = filename.split("_")[0]

            if prefix not in masks:
                return "Format nama file salah (prefix tidak cocok dengan mask yang tersedia)"

            mask = masks[prefix]

            file_bytes = file.read()
            nparr = np.frombuffer(file_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if image is None:
                return "Gagal membaca berkas gambar yang diunggah"

            h, w = mask.shape
            image = cv2.resize(image, (w, h))

            thresh = np.where(mask > 127, 255, 0).astype(np.uint8)

            contours, _ = cv2.findContours(
                thresh,
                cv2.RETR_EXTERNAL, #Ambil contour luar
                cv2.CHAIN_APPROX_SIMPLE #Optimasi penyimpanan contour.
            )

            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 500:
                    continue

                slot_mask = np.zeros(mask.shape, dtype=np.uint8)
                cv2.drawContours(slot_mask, [contour], -1, 255, -1)

                mask_3d = np.expand_dims(slot_mask, axis=2) / 255.0
                slot = (image * mask_3d).astype(np.uint8)

                x, y, ww, hh = cv2.boundingRect(contour)
                crop = slot[y:y+hh, x:x+ww]

                status = empty_or_not(crop)

                if status:
                    color = (0, 255, 0)
                    kosong += 1
                else:
                    color = (0, 0, 255)
                    terisi += 1

                cv2.drawContours(image, [contour], -1, color, 2)

            _, buffer = cv2.imencode('.jpg', image)
            img_base64 = base64.b64encode(buffer).decode('utf-8')
            image_file = f"data:image/jpeg;base64,{img_base64}"

    return render_template(
        "index.html",
        image_file=image_file,
        kosong=kosong,
        terisi=terisi
    )


if __name__ == '__main__':
    app.run(debug=True)