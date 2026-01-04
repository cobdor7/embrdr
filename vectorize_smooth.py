import cv2
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

def image_to_contours(image_source,
                      blur_ksize=3,
                      thresh1=50,
                      thresh2=150,
                      dilate_iter=1,
                      morph_size=3,
                      min_points=10):
    """
    For each color region in the reduced image:
      - mask that color
      - blur the masked grayscale
      - run Canny
      - dilate, morph, skeletonize
      - find & filter contours
    Returns img_np, list of (color, [contours])
    """
    img = Image.open(image_source).convert("RGB")
    img_np = np.array(img)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    unique_colors = np.unique(img_np.reshape(-1, 3), axis=0)
    contours_by_color = []

    morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (morph_size, morph_size))

    for color in unique_colors:
        mask = (np.all(img_np == color, axis=-1)).astype(np.uint8)
        gray_masked = cv2.bitwise_and(gray, gray, mask=mask)

        k = int(blur_ksize)
        if k % 2 == 0:
            k += 1
        blurred = cv2.GaussianBlur(gray_masked, (k, k), 0)

        edges = cv2.Canny(blurred, thresh1, thresh2)
        dilated = cv2.dilate(edges, None, iterations=dilate_iter)
        closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, morph_kernel)
        skeleton = skeletonize(closed // 255, method='lee').astype(np.uint8) * 255

        cnts, _ = cv2.findContours(skeleton, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        valid = []
        for cnt in cnts:
            if len(cnt) < min_points:
                continue
            if not np.allclose(cnt[0], cnt[-1], atol=2):
                continue
            valid.append(cnt)

        if valid:
            contours_by_color.append((tuple(int(c) for c in color), valid))

    return img_np, contours_by_color