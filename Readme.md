# Real-Time Object Detection Using YOLOv4 Through Laptop Camera
---
## Aim

To write a Python program using YOLOv4 and OpenCV to perform real-time object detection through the laptop webcam and display the detected objects with bounding boxes, class labels, and confidence scores.
---
## 🛠️ Software Used

- Anaconda / Python 3.x
- Jupyter Notebook / VS Code
- OpenCV (`cv2`)
- NumPy (`numpy`)
- YOLOv4 Configuration File (`yolov4.cfg`)
- YOLOv4 Weights File (`yolov4.weights`)
- COCO Class Names File (`coco.names`)

---
## ⚙️ Algorithm

### Step 1:
Import the required libraries such as OpenCV and NumPy.

### Step 2:
Load the YOLOv4 configuration file, weights file, and COCO class labels.

### Step 3:
Initialize the webcam using `cv2.VideoCapture()`.

### Step 4:
Capture video frames continuously from the webcam.

### Step 5:
Convert each frame into a blob using `cv2.dnn.blobFromImage()`.

### Step 6:
Perform a forward pass through the YOLOv4 network to detect objects.

### Step 7:
Extract bounding box coordinates, class IDs, and confidence scores from the detections.

### Step 8:
Apply Non-Maximum Suppression (NMS) to eliminate redundant overlapping boxes.

### Step 9:
Draw bounding boxes and labels around detected objects.

### Step 10:
Display the processed video stream in real time.

### Step 11:
Press the **ESC** key to stop the program and release the webcam resources.

---

## 💻 Program

### Developed By:
**Name:** Keerthivasan K S

### Register No:
**212224230120**

```python
import cv2
import numpy as np
```

### Load YOLOv4 Model

```python
net = cv2.dnn.readNet("yolov4.weights", "yolov4.cfg")

with open("coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]
```

### Get Output Layers

```python
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
```

### Initialize Webcam

```python
cap = cv2.VideoCapture(0)
```

### Perform Real-Time Object Detection

```python
while True:
    ret, frame = cap.read()

    if not ret:
        break

    height, width, channels = frame.shape

    blob = cv2.dnn.blobFromImage(
        frame,
        1 / 255.0,
        (416, 416),
        swapRB=True,
        crop=False
    )

    net.setInput(blob)
    outputs = net.forward(output_layers)

    boxes = []
    confidences = []
    class_ids = []

    for output in outputs:
        for detection in output:

            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]

            if confidence > 0.5:

                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)

                w = int(detection[2] * width)
                h = int(detection[3] * height)

                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)
```

### Apply Non-Maximum Suppression

```python
    indexes = cv2.dnn.NMSBoxes(
        boxes,
        confidences,
        0.5,
        0.4
    )
```

### Draw Bounding Boxes and Labels

```python
    for i in range(len(boxes)):
        if i in indexes:

            x, y, w, h = boxes[i]

            label = classes[class_ids[i]]
            confidence = confidences[i]

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"{label} {confidence:.2f}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )
```

### Display Output

```python
    cv2.imshow(
        "YOLOv4 Real-Time Object Detection",
        frame
    )

    if cv2.waitKey(1) & 0xFF == 27:
        break
```

### Release Resources

```python
cap.release()
cv2.destroyAllWindows()
```

---

## Output

### i) Webcam Initialization

The webcam is successfully initialized and starts capturing live video frames.

**Insert Screenshot Here**

---

### ii) Object Detection on Live Video Stream

Objects present in the webcam feed are detected by the YOLOv4 model.

**Insert Screenshot Here**

---

### iii) Bounding Boxes with Class Labels

Detected objects are highlighted with bounding boxes and corresponding class labels.

**Insert Screenshot Here**

---

### iv) Detection with Confidence Scores

The confidence score of each detected object is displayed along with the label.

**Insert Screenshot Here**

---

### v) Real-Time Object Detection Output

The final output displays multiple detected objects in real time with labels and confidence values.

**Insert Screenshot Here**

---

## Result

Thus, the YOLOv4 model is successfully implemented using OpenCV to perform real-time object detection through the laptop camera. The detected objects are identified and displayed with bounding boxes, class labels, and confidence scores in the live video stream.
