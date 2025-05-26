# vectorize_smooth.py

import cv2
import numpy as np
from PIL import Image

def image_to_contours(image_source,
                      blur_ksize=3,
                      thresh1=50,
                      thresh2=150,
                      min_points=10):
    """
    For each color region in the reduced image:
      - mask that color
      - blur the masked grayscale
      - run cv2.Canny(thresh1, thresh2)
      - find & filter contours
    Returns img_np, list of (color, [contours])
    """
    # 1) load & prep
    img = Image.open(image_source).convert("RGB")
    img_np = np.array(img)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    # 2) get all unique colors
    unique_colors = np.unique(img_np.reshape(-1, 3), axis=0)

    contours_by_color = []

    # 3) for each color mask
    for color in unique_colors:
        # build binary mask of this color
        mask = (np.all(img_np == color, axis=-1)).astype(np.uint8)

        # apply mask to gray
        gray_masked = cv2.bitwise_and(gray, gray, mask=mask)

        # blur (ensure odd ksize)
        k = int(blur_ksize)
        if k % 2 == 0:
            k += 1
        blurred = cv2.GaussianBlur(gray_masked, (k, k), 0)

        # Canny
        #edges = cv2.Canny(blurred, thresh1, thresh2)

        # find contours
        cnts, _ = cv2.findContours(blurred, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        valid = []
        for cnt in cnts:
            # length check
            if len(cnt) < min_points:
                continue
            # closed?
            if not np.allclose(cnt[0], cnt[-1], atol=2):
                continue
            valid.append(cnt)

        if valid:
            contours_by_color.append((tuple(int(c) for c in color), valid))

    return img_np, contours_by_color
