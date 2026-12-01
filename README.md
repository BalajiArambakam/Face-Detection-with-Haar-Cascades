# Face Detection using Haar Cascades with OpenCV and Matplotlib

## Aim

To write a Python program using OpenCV to perform the following image manipulations:

i) Extract ROI (Region of Interest) from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with labels in real-time video using a webcam.

## Software Required

1. Anaconda - Python 3.7 or above
2. OpenCV library (`opencv-python`)
3. NumPy library
4. Matplotlib library
5. Jupyter Notebook or any Python IDE (VS Code, PyCharm)

## Algorithm

### I) Load and Display Images

**Step 1:** Import the necessary Python libraries such as NumPy, OpenCV and Matplotlib.

**Step 2:** Load the input image using `cv2.imread()`.

**Step 3:** Convert the image into grayscale using `cv2.cvtColor()`.

**Step 4:** Display the original and grayscale images using `plt.imshow()`.

### II) Extract ROI from an Image

**Step 1:** Load the input image.

**Step 2:** Specify the coordinates of the Region of Interest (ROI).

**Step 3:** Extract the required region using NumPy array slicing.

**Step 4:** Display the extracted ROI using Matplotlib.

### III) Load Haar Cascade Classifiers

**Step 1:** Load the Haar Cascade XML file for face detection using `cv2.CascadeClassifier()`.

**Step 2:** Load the Haar Cascade XML file for eye detection.

**Step 3:** Check whether the cascade classifiers are loaded successfully.

### IV) Perform Face Detection in Static Images

**Step 1:** Define a function named `detect_face()` that takes an image as input.

**Step 2:** Convert the input image into grayscale.

**Step 3:** Use `face_cascade.detectMultiScale()` to detect faces.

**Step 4:** Draw rectangles around the detected faces using `cv2.rectangle()`.

**Step 5:** Return the processed image with detected faces highlighted.

### V) Perform Eye Detection in Images

**Step 1:** Define a function named `detect_eyes()` that takes an image as input.

**Step 2:** Convert the input image into grayscale.

**Step 3:** Use `eye_cascade.detectMultiScale()` to detect eyes.

**Step 4:** Draw rectangles around the detected eyes using `cv2.rectangle()`.

**Step 5:** Return the processed image with detected eyes highlighted.

### VI) Display Detection Results on Images

**Step 1:** Call the `detect_face()` function on the input image.

**Step 2:** Call the `detect_eyes()` function on the input image.

**Step 3:** Display the detected faces and eyes using `plt.imshow()`.

**Step 4:** Add suitable titles to the output images.

### VII) Perform Face Detection on Real-Time Webcam Video

**Step 1:** Capture video from the webcam using `cv2.VideoCapture(0)`.

**Step 2:** Read video frames continuously using a loop.

**Step 3:** Convert each video frame into grayscale.

**Step 4:** Apply the `detect_face()` function to detect faces in each frame.

**Step 5:** Draw rectangles around detected faces and add labels using `cv2.putText()`.

**Step 6:** Display the processed video using `cv2.imshow()`.

**Step 7:** Press the ESC key (key code 27) to exit the video window.

**Step 8:** Release the video capture using `cap.release()` and close all windows using `cv2.destroyAllWindows()`.

## Program

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('face.jpg')
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis('off')
plt.show()

roi = image[50:250, 50:250]
plt.imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
plt.title("Extracted ROI")
plt.axis('off')
plt.show()

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

def detect_face(img):
    result = img.copy()
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(result, (x, y), (x+w, y+h), (255, 255, 255), 3)

    return result

def detect_eyes(img):
    result = img.copy()
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    eyes = eye_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in eyes:
        cv2.rectangle(result, (x, y), (x+w, y+h), (255, 255, 255), 3)

    return result

face_result = detect_face(image)
eye_result = detect_eyes(image)

plt.imshow(cv2.cvtColor(face_result, cv2.COLOR_BGR2RGB))
plt.title("Face Detection")
plt.axis('off')
plt.show()

plt.imshow(cv2.cvtColor(eye_result, cv2.COLOR_BGR2RGB))
plt.title("Eye Detection")
plt.axis('off')
plt.show()

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, "Face Detected", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Real-Time Face Detection", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
```

## Output

### I) Original Image

### II) Extracted ROI

### III) Face Detection in Static Image

### IV) Eye Detection in Static Image

### V) Real-Time Face Detection with Label

## Result

Thus, the Python program for extracting the Region of Interest (ROI), detecting faces and eyes using Haar Cascade classifiers, and performing real-time face detection with labels using a webcam was successfully implemented using OpenCV and Matplotlib.
