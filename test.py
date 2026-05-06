import cv2
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier
import numpy as np
import math

# Initialize camera
cap = cv2.VideoCapture(0)

# Hand detector (max 2 hands)
detector = HandDetector(maxHands=2)

# Load classifier model
classifier = Classifier(
    r"F:\Sign-Language-detection-main\Sign-Language-detection-main\pp\keras_model.h5",
    r"F:\Sign-Language-detection-main\Sign-Language-detection-main\pp\labels.txt"
)

# Constants
offset = 20
imgSize = 300
counter = 0

# Define class labels
labels = [
    "Hello", "Yes", "No", "Thank you", "I Love You", "Peace", "Telephone",
    "Good Luck", "Goodbye", "Okay", "Very Good", "Loser",
    "Down", "Pain", "Understand"
]

while True:
    success, img = cap.read()
    if not success:
        print("Failed to capture image")
        continue  # Skip iteration if frame is not captured

    imgOutput = img.copy()
    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]  # Process first detected hand
        x, y, w, h = hand['bbox']

        # Create white background image
        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255

        # Ensure cropping does not go out of bounds
        x1, y1 = max(0, x - offset), max(0, y - offset)
        x2, y2 = min(img.shape[1], x + w + offset), min(img.shape[0], y + h + offset)
        imgCrop = img[y1:y2, x1:x2]

        try:
            imgCropShape = imgCrop.shape
            aspectRatio = h / w

            if aspectRatio > 1:  # Tall image
                k = imgSize / h
                wCal = math.ceil(k * w)
                imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                wGap = math.ceil((imgSize - wCal) / 2)
                imgWhite[:, wGap: wGap + wCal] = imgResize

            else:  # Wide image
                k = imgSize / w
                hCal = math.ceil(k * h)
                imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                hGap = math.ceil((imgSize - hCal) / 2)
                imgWhite[hGap: hGap + hCal, :] = imgResize

            # Prediction
            prediction, index = classifier.getPrediction(imgWhite, draw=False)

            # Draw bounding box & label
            cv2.rectangle(imgOutput, (x1, y1 - 70), (x1 + 400, y1 - 20), (0, 255, 0), cv2.FILLED)
            cv2.putText(imgOutput, labels[index], (x1, y1 - 30), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 0, 0), 2)
            cv2.rectangle(imgOutput, (x1, y1), (x2, y2), (0, 255, 0), 4)

            # Display cropped and processed images
            cv2.imshow('ImageCrop', imgCrop)
            cv2.imshow('ImageWhite', imgWhite)

        except Exception as e:
            print("Error processing image:", e)

    # Show main output
    cv2.imshow('Image', imgOutput)
    cv2.waitKey(1)
