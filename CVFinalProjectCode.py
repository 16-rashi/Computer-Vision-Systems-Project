import face_recognition
import imutils
import pickle
import cv2
import numpy as np
import time
import tflite_runtime.interpreter as tflite
import matplotlib.pyplot as plt

currentname = "unknown"
encodingsP = "encodings1.pickle"

# Loading face recognition encodings
print("[INFO] Loading encodings and face detector...")
data = pickle.loads(open(encodingsP, "rb").read())

# Object detection model
print("[INFO] Loading object detection model...")
model_path = 'models/model.tflite'
labels_path = 'models/labels.txt'
threshold = 0.5

# Models and their labels
interpreter = tflite.Interpreter(model_path=model_path)
with open(labels_path, 'r') as f:
    labels = [line.strip() for line in f.readlines()]
interpreter.allocate_tensors()

# Getting model input and output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
height, width = input_details[0]['shape'][1], input_details[0]['shape'][2]
floating_model = (input_details[0]['dtype'] == np.float32)
input_mean, input_std = 120.5, 120.5


print("[INFO] Starting real-time video capture...")
cap = cv2.VideoCapture(0)  

if not cap.isOpened():
    print("[ERROR] Could not open webcam.")
    exit()

frame_rate = .9
duration = 45
start_time = time.time()

# Video properties of the output is achieved here
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Initializing VideoWriter to get the MP4 output
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Use codec for MP4 files
out = cv2.VideoWriter('output.mp4', fourcc, frame_rate, (frame_width, frame_height))

# Storing the data for plotting
time_stamps = []  # Times corresponding to frames
person_presence = {}  # Storing person detection intervals and confidence levels
object_presence = {}  # Storing object detection intervals and confidence levels

while time.time() - start_time < duration:
    # Read frame from webcam
    ret, frame = cap.read()
    if not ret:
        print("[INFO] Unable to capture frame. Exiting.")
        break

    # Current time
    current_time = time.time() - start_time
    time_stamps.append(current_time)

    # Resizing frame to speed up processing
    frame = imutils.resize(frame, width=500)

    # Face Detection
    face_boxes = face_recognition.face_locations(frame)
    face_encodings = face_recognition.face_encodings(frame, face_boxes)
    detected_faces = []

    for encoding in face_encodings:
        matches = face_recognition.compare_faces(data["encodings"], encoding)
        name = "Unknown"

        if True in matches:
            matched_idxs = [i for (i, b) in enumerate(matches) if b]
            counts = {}

            for i in matched_idxs:
                name = data["names"][i]
                counts[name] = counts.get(name, 0) + 1

            face_distances = face_recognition.face_distance(data["encodings"], encoding)
            best_match_index = np.argmin(face_distances)  # Find the best match
            confidence = max(0, 100 - (face_distances[best_match_index] * 100))
            name = max(counts, key=counts.get)

            # Person presence is updated
            if name not in person_presence:
                person_presence[name] = {'times': [], 'confidences': []}
            person_presence[name]['times'].append(current_time)
            person_presence[name]['confidences'].append(confidence)

        detected_faces.append(name)

    # Object Detection
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_resized = cv2.resize(frame_rgb, (width, height))
    input_data = np.expand_dims(frame_resized, axis=0)

    if floating_model:
        input_data = (np.float32(input_data) - input_mean) / input_std

    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()

    obj_boxes = interpreter.get_tensor(output_details[0]['index'])[0]
    obj_classes = interpreter.get_tensor(output_details[1]['index'])[0]
    obj_scores = interpreter.get_tensor(output_details[2]['index'])[0]

    for i in range(len(obj_scores)):
        if obj_scores[i] > threshold:
            label = labels[int(obj_classes[i])]
            confidence = obj_scores[i] * 100

            # Removing the "person" detection from model
            if label.lower() == "person":
                continue

            # Updating the object presence in the frame
            if label not in object_presence:
                object_presence[label] = {'times': [], 'confidences': []}
            object_presence[label]['times'].append(current_time)
            object_presence[label]['confidences'].append(confidence)

            # Extracting the bounding box and scaling it to the original frame size
            ymin, xmin, ymax, xmax = obj_boxes[i]
            xmin = int(xmin * frame.shape[1])
            xmax = int(xmax * frame.shape[1])
            ymin = int(ymin * frame.shape[0])
            ymax = int(ymax * frame.shape[0])

            # Drawing the bounding box and labelling
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            text = f"{label}: {confidence:.2f}%"
            y = ymin - 10 if ymin - 10 > 10 else ymin + 10
            cv2.putText(frame, text, (xmin, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Labelling the detected face with their names
    for ((top, right, bottom, left), name) in zip(face_boxes, detected_faces):
        text = f"{name}: {confidence:.2f}%"
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
        y = top - 15 if top - 15 > 15 else top + 15
        cv2.putText(frame, text, (left, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Saving the video
    out.write(cv2.resize(frame, (frame_width, frame_height)))

    # Displaying the frame
    cv2.imshow("Face and Object Detection", frame)

    # Quit key
    if cv2.waitKey(1) == ord('q'):
        break

# webcam released and closing windows
cap.release()
out.release()
cv2.destroyAllWindows()

# plotting the output
plt.figure(figsize=(12, 6))

# Plotting person presence
for person, data in person_presence.items():
    plt.plot(data['times'], data['confidences'], label=f"Person: {person}")

# Plotting object presence
for obj, data in object_presence.items():
    plt.plot(data['times'], data['confidences'], label=f"Object: {obj}")

plt.xlabel("Time (s)")
plt.ylabel("Confidence Level (%)")
plt.title("Confidence Levels of objects and faces vs Time")
plt.legend(loc='best')
plt.grid(True)
plt.savefig("plot.png")
plt.show()
