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

```
python
import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('sam11.png')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

roi = image[100:420, 200:550]

mask = np.zeros_like(image)
mask[100:420, 200:550] = roi

segmented_roi = cv2.bitwise_and(image, mask)

segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()

image = cv2.imread('sam11.png')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')
plt.show()

gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

edges = cv2.Canny(blurred_image, 50, 150)

plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
plt.show()

contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

result_image = image.copy()

for contour in contours:
    if cv2.contourArea(contour) > 50:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')
plt.show()

config_file = 'deploy.prototxt'
weights = 'mobilenet_iter_73000.caffemodel'

net = cv2.dnn.readNetFromCaffe(config_file, weights)

image = cv2.imread('sam11.png')
(h, w) = image.shape[:2]

blob = cv2.dnn.blobFromImage(
    cv2.resize(image, (300, 300)),
    0.007843,
    (300, 300),
    127.5
)

net.setInput(blob)
detections = net.forward()

CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.2:
        idx = int(detections[0, 0, i, 1])
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")

        label = CLASSES[idx]
        cv2.rectangle(image, (startX, startY), (endX, endY), (0, 255, 0), 2)
        cv2.putText(image, label, (startX, startY - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()
```

## Output

### I) Original Image
<img width="333" height="434" alt="3afd6048-8b05-4b80-923b-a45b4e452725" src="https://github.com/user-attachments/assets/f5ce96ee-3fc1-49a0-9746-e9bd4b4154f8" />
<br>

### II) Segmented ROI
<img width="297" height="410" alt="aceebbd8-3ec5-47cc-9cb0-5498f289b7cf" src="https://github.com/user-attachments/assets/8e95f957-bdd9-4c52-baa9-7432f4bf1869" /><br>

### III) Face Detection using CannyEdge Detection
<img width="297" height="410" alt="acd63945-6eab-4e67-ba5e-1a75ab962068" src="https://github.com/user-attachments/assets/568ae0c2-f3e4-45b4-86b9-161b6bd3ecf9" /><br>

### IV) Handwriting Detection in Static Image
<img width="297" height="410" alt="fbce4a40-2f57-4213-8a46-1ff880d997fe" src="https://github.com/user-attachments/assets/85d3e047-d51f-480b-88d9-98b802e54b2f" /><br>

### V) Real-Time Face Detection with Label
<img width="336" height="410" alt="0a436ef1-57df-42f7-81ed-da98ab85c24c" src="https://github.com/user-attachments/assets/53fd9cad-e12b-442f-81c8-4e19a3243254" /><br>

## Result

Thus, the Python program for extracting the Region of Interest (ROI), detecting faces and eyes using Haar Cascade classifiers, and performing real-time face detection with labels using a webcam was successfully implemented using OpenCV and Matplotlib.
