import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load your trained model (change path as needed)
MODEL_PATH = "model.h5"
model = load_model(MODEL_PATH)

# Model input size (adjust if different)
IMG_SIZE = 224

def preprocess_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError("Image not found or cannot be opened.")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img_norm = img_resized / 255.0
    img_expanded = np.expand_dims(img_norm, axis=0)
    return img_expanded, img_rgb

def predict_mask(image_array):
    preds = model.predict(image_array)
    class_idx = np.argmax(preds, axis=1)[0]
    confidence = preds[0][class_idx]
    return class_idx, confidence

def annotate_image(image, label, confidence):
    # Draw label text on the image
    label_text = f"{label}: {confidence*100:.2f}%"
    cv2.putText(image, label_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    return image

def open_file():
    file_path = filedialog.askopenfilename(filetypes=[
        ("Image Files", "*.jpg *.jpeg *.png"),
        ("All Files", "*.*")])
    if not file_path:
        return

    try:
        img_array, img_rgb = preprocess_image(file_path)
        class_idx, confidence = predict_mask(img_array)
        label = "Mask On" if class_idx == 0 else "No Mask"

        # Annotate the image with prediction
        annotated_img = annotate_image(img_rgb.copy(), label, confidence)

        # Convert images to PhotoImage for Tkinter display
        img_orig = Image.fromarray(img_rgb)
        img_annotated = Image.fromarray(annotated_img)

        img_orig = img_orig.resize((300, 200))
        img_annotated = img_annotated.resize((300, 200))

        photo_orig = ImageTk.PhotoImage(img_orig)
        photo_annotated = ImageTk.PhotoImage(img_annotated)

        label_original.config(image=photo_orig)
        label_original.image = photo_orig

        label_result.config(image=photo_annotated)
        label_result.image = photo_annotated

        result_text.config(text=f"Prediction: {label} ({confidence*100:.2f}%)")

    except Exception as e:
        messagebox.showerror("Error", str(e))

# GUI setup
root = tk.Tk()
root.title("Mask Detection GUI")
root.geometry("650x400")

btn_load = tk.Button(root, text="Open Image", command=open_file, font=("Arial", 14))
btn_load.pack(pady=10)

frame = tk.Frame(root)
frame.pack()

label_original = tk.Label(frame, text="Original Image")
label_original.pack(side="left", padx=10)

label_result = tk.Label(frame, text="Prediction Result")
label_result.pack(side="right", padx=10)

result_text = tk.Label(root, text="", font=("Arial", 16))
result_text.pack(pady=10)

root.mainloop()
