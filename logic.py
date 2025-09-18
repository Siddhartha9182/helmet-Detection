import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
import cv2 as cv
import numpy as np
from keras.models import model_from_json
import os
import sys

# Global variables
filename = None
loaded_model = None
class_labels = []
cnn_model = None
cnn_layer_names = None
confThreshold = 0.5
nmsThreshold = 0.4
inpWidth = 416
inpHeight = 416
labels_value = []
option = 0

# Main window setup
main = tk.Tk()
main.title("Helmet Detection")
main.geometry("800x700")

# --- Model and Library Loading ---
def load_models_and_libraries():
    """Load all necessary models, weights, and class labels."""
    global labels_value, cnn_model, cnn_layer_names, class_labels

    try:
        # Load license plate model
        with open('Models/model.json', "r") as json_file:
            loaded_model_json = json_file.read()
            plate_detecter = model_from_json(loaded_model_json)
        plate_detecter.load_weights("Models/model_weights.h5")
        plate_detecter._make_predict_function()

        # Load license plate labels (assuming these are plate characters)
        with open("Models/labels.txt", "r") as file:
            labels_value = [line.strip() for line in file]

        # Load YOLOv3 model for object detection (person, motorbike, helmet)
        classesFile = "Models/obj.names"
        with open(classesFile, 'rt') as f:
            class_labels = f.read().rstrip('\n').split('\n')

        modelConfiguration = "Models/yolov3-obj.cfg"
        modelWeights = "Models/yolov3-obj_2400.weights"
        cnn_model = cv.dnn.readNetFromDarknet(modelConfiguration, modelWeights)
        cnn_model.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
        cnn_model.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
        cnn_layer_names = [cnn_model.getLayerNames()[i[0] - 1] for i in cnn_model.getUnconnectedOutLayers()]
        
        print("Models and libraries loaded successfully.")

    except Exception as e:
        messagebox.showerror("Error", f"Failed to load models or libraries: {e}")
        sys.exit()

def getOutputsNames(net):
    """Get the names of the output layers."""
    layersNames = net.getLayerNames()
    return [layersNames[i[0] - 1] for i in net.getUnconnectedOutLayers()]

def postprocess(frame, outs, option):
    """Process the output of the object detection network."""
    frameHeight, frameWidth = frame.shape[:2]
    classIds, confidences, boxes = [], [], []

    for out in outs:
        for detection in out:
            scores = detection[5:]
            classId = np.argmax(scores)
            confidence = scores[classId]
            if confidence > confThreshold:
                center_x, center_y = int(detection[0] * frameWidth), int(detection[1] * frameHeight)
                width, height = int(detection[2] * frameWidth), int(detection[3] * frameHeight)
                left, top = int(center_x - width / 2), int(center_y - height / 2)
                classIds.append(classId)
                confidences.append(float(confidence))
                boxes.append([left, top, width, height])

    indices = cv2.dnn.NMSBoxes(boxes, confidences, confThreshold, nmsThreshold)
    
    found_helmet = False
    
    if len(indices) > 0:
        for i in indices.flatten():
            box = boxes[i]
            left, top, width, height = box[0], box[1], box[2], box[3]
            label = f'{class_labels[classIds[i]]}: {confidences[i]:.2f}'
            
            # Draw bounding box and label
            cv.rectangle(frame, (left, top), (left + width, top + height), (255, 178, 50), 3)
            labelSize, _ = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv.rectangle(frame, (left, top - labelSize[1] - 5), (left + labelSize[0], top), (255, 178, 50), cv.FILLED)
            cv.putText(frame, label, (left, top - 2), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

            if class_labels[classIds[i]] == 'Helmet':
                found_helmet = True

    return frame, found_helmet

# --- GUI Functions ---
def upload_image():
    """Open a file dialog to upload an image."""
    global filename
    filename = filedialog.askopenfilename(initialdir="bikes")
    if filename:
        messagebox.showinfo("File Upload", "Image file loaded successfully.")
        
def detect_objects_in_image():
    """Detect persons and motorbikes in the uploaded image."""
    global filename, option
    if not filename:
        messagebox.showerror("Error", "Please upload an image first.")
        return

    image = cv.imread(filename)
    if image is None:
        messagebox.showerror("Error", "Could not read the image file.")
        return

    blob = cv.dnn.blobFromImage(image, 1/255, (inpWidth, inpHeight), [0, 0, 0], 1, crop=False)
    cnn_model.setInput(blob)
    outs = cnn_model.forward(cnn_layer_names)
    
    found_person_or_bike = False
    for out in outs:
        for detection in out:
            scores = detection[5:]
            classId = np.argmax(scores)
            label = class_labels[classId]
            if label in ['person', 'motorbike']:
                found_person_or_bike = True
                break
        if found_person_or_bike:
            break

    if found_person_or_bike:
        messagebox.showinfo("Detection Result", "Person or Motorbike detected. You can now check for a helmet.")
        option = 1
    else:
        messagebox.showinfo("Detection Result", "No person or motorbike detected.")
        option = 0
        
    display_image(image)

def detect_helmet_and_plate():
    """Detect helmets and number plates if a person/motorbike was found."""
    global filename, option
    if option != 1:
        messagebox.showerror("Error", "Please detect a person/motorbike first.")
        return

    frame = cv.imread(filename)
    if frame is None:
        messagebox.showerror("Error", "Could not read the image file.")
        return

    blob = cv.dnn.blobFromImage(frame, 1/255, (inpWidth, inpHeight), [0, 0, 0], 1, crop=False)
    cnn_model.setInput(blob)
    outs = cnn_model.forward(cnn_layer_names)
    
    processed_frame, helmet_found = postprocess(frame, outs, option)

    # Simplified license plate detection logic
    # This is a placeholder and assumes a fixed ROI or a pre-cropped plate image
    # A real application would require an additional detection step for the plate
    plate_text = "N/A"
    if helmet_found:
        # Assuming a part of the image contains the plate, or a separate plate detection model is used
        # For demonstration, let's pretend a plate was found and classified
        # Here's a very simple and likely incorrect example of using the plate_detecter model
        # The correct way would be to first detect the plate, crop it, and then pass it to this model.
        img = cv.imread(filename)
        img = cv.resize(img, (64, 64))
        im2arr = np.array(img)
        im2arr = np.reshape(im2arr, (1, 64, 64, 3))
        im2arr = im2arr.astype('float32') / 255.0
        preds = plate_detecter.predict(im2arr)
        predict = np.argmax(preds)
        plate_text = labels_value[predict]
        
    textarea.delete('1.0', tk.END)
    textarea.insert(tk.END, f"Number plate detected as: {plate_text}\n")
    if helmet_found:
        textarea.insert(tk.END, "Helmet detected.\n")
    else:
        textarea.insert(tk.END, "No helmet detected.\n")
    
    display_image(processed_frame)

def display_image(image):
    """Display an image in a new window."""
    cv.imshow("Detection Result", image)
    cv.waitKey(0)
    cv.destroyAllWindows()

def video_helmet_detect():
    """Detect objects in a video file."""
    videofile = filedialog.askopenfilename(initialdir="videos")
    if not videofile:
        return
        
    cap = cv.VideoCapture(videofile)
    if not cap.isOpened():
        messagebox.showerror("Error", "Failed to open video file.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        blob = cv.dnn.blobFromImage(frame, 1/255, (inpWidth, inpHeight), [0, 0, 0], 1, crop=False)
        cnn_model.setInput(blob)
        outs = cnn_model.forward(cnn_layer_names)
        
        processed_frame, _ = postprocess(frame, outs, 1)

        cv.imshow("Video Prediction", processed_frame)
        if cv.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv.destroyAllWindows()

def exit_app():
    """Exit the application."""
    main.destroy()

# --- GUI Elements ---
font = ('times', 16, 'bold')
title = tk.Label(main, text='Helmet & Number Plate Detection', justify=tk.LEFT)
title.config(bg='lavender blush', fg='DarkOrchid1', font=font, height=3, width=120)
title.pack()

font1 = ('times', 14, 'bold')
tk.Button(main, text="Upload Image", command=upload_image, font=font1).place(x=200, y=100)
tk.Button(main, text="Detect Motorbike & Person", command=detect_objects_in_image, font=font1).place(x=200, y=150)
tk.Button(main, text="Detect Helmet & Plate", command=detect_helmet_and_plate, font=font1).place(x=200, y=200)
tk.Button(main, text="Process Video", command=video_helmet_detect, font=font1).place(x=200, y=250)
tk.Button(main, text="Exit", command=exit_app, font=font1).place(x=200, y=300)

font2 = ('times', 12, 'bold')
textarea = tk.Text(main, height=15, width=60)
scroll = tk.Scrollbar(textarea)
textarea.configure(yscrollcommand=scroll.set)
textarea.place(x=10, y=350)
textarea.config(font=font2)

load_models_and_libraries()

main.config(bg='light coral')
main.mainloop()
