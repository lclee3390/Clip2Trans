import cv2
import numpy as np

img = cv2.imread("test2.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
gray = clahe.apply(gray)

blur = cv2.medianBlur(gray, 3)

bw = cv2.adaptiveThreshold(
    blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 35, 15
)

kernel = np.ones((2,2), np.uint8)
clean = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel, iterations=1)

cv2.imwrite("clean.png", clean)
