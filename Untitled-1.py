
import cv2
import numpy as np
import os
import json
import tkinter as tk
from tkinter import simpledialog, messagebox, ttk
from PIL import Image, ImageTk
import time
import logging
from plyer import notification
import torch
from facenet_pytorch import InceptionResnetV1
from sklearn.svm import SVC
import sys
import joblib
import platform

sys.path.insert(0, os.path.abspath('./yolov5'))

# Correct YOLOv5 imports
from models.common import DetectMultiBackend
from utils.general import non_max_suppression
from utils.torch_utils import select_device
from utils.augmentations import letterbox

def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None):
    if ratio_pad is None:
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]
    coords[:, [0, 2]] -= pad[0]
    coords[:, [1, 3]] -= pad[1]
    coords[:, :4] /= gain
    coords[:, :4] = coords[:, :4].clamp(min=0)
    return coords

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class FaceRecognitionCNN:
    def __init__(self):
        self.encoder = InceptionResnetV1(pretrained='vggface2').eval()
        self.classifier = SVC(kernel='linear', probability=True)
        self.embeddings = []
        self.labels = []
        self.name_map = {}
        self.device = torch.device("cpu")
        self.model = self.encoder

    def extract_embedding(self, face_img):
        face_img = cv2.resize(face_img, (160, 160))
        face_tensor = torch.tensor(face_img / 255., dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.no_grad():
            emb = self.model(face_tensor)
            return emb.cpu().numpy()[0]

    def add_sample(self, face_img, label):
        emb = self.extract_embedding(face_img)
        self.embeddings.append(emb)
        self.labels.append(label)

    def train(self):
        if not self.embeddings or not self.labels:
            logging.warning("No embeddings or labels to train on.")
            return

        if len(set(self.labels)) < 2:
            logging.warning("Need at least two different classes to train SVM.")
            return

        self.classifier.fit(self.embeddings, self.labels)
        logging.info("SVM training complete.")
        joblib.dump(self.classifier, 'svm_model.pkl')
        np.save('embeddings.npy', self.embeddings)
        np.save('labels.npy', self.labels)
        with open('names.json', 'w') as f:
            json.dump(self.name_map, f)

    def predict(self, face_img, threshold=75):
        if not self.classifier or not self.embeddings:
            return "Unknown", 0.0
        emb = self.extract_embedding(face_img)
        probs = self.classifier.predict_proba([emb])[0]
        confidence = np.max(probs) * 100
        pred_label = self.classifier.classes_[np.argmax(probs)]
        if confidence < threshold:
            return "Unknown", confidence
        return pred_label, confidence

class FaceRecognitionSystem:
    def __init__(self, master):
        self.master = master
        self.master.title("AI Face Recognition - Smart Door System")
        self.master.geometry("800x700")

        self.config = {
            'sample_count': 50,
            'confidence_threshold': 75,
            'min_face_size': 100,
            'video_size': (640, 480),
            'required_recognition_time': 2.0
        }

        Door simulation variables
        self.last_recognized_name = None
        self.recognition_start_time = None
        self.door_open = False
        self.door_status_text = tk.StringVar(value="Door Status: LOCKED")
        self.door_status_color = "red"

        try:
            self.device = select_device('')
            if platform.system() == 'Windows':
                import pathlib
                pathlib.PosixPath = pathlib.WindowsPath
            self.yolo_model = DetectMultiBackend('WIDER.pt', device=self.device)
            self.yolo_stride = self.yolo_model.stride
            logging.info("Custom YOLO face detection model loaded.")
        except Exception as e:
            logging.error(f"Error loading YOLO model: {e}")
            messagebox.showerror("Model Load Error", str(e))
            self.master.destroy()
            return

        self.name_map = {}
        self.current_user_id = 0
        self.sample_progress = 0
        self.sample_name = ""
        self.recognizer_cnn = FaceRecognitionCNN()
        self.is_sampling = False
        self.setup_gui()
        self.setup_video()
        self.load_data()

    def setup_gui(self):
        # Main container
        main_frame = ttk.Frame(self.master, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Video frame
        self.video_frame = ttk.LabelFrame(main_frame, text="Live Feed")
        self.video_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        self.video_label = ttk.Label(self.video_frame)
        self.video_label.pack()

        # Door status display
        door_frame = ttk.Frame(main_frame)
        door_frame.pack(fill=tk.X, pady=10)
        self.door_label = ttk.Label(door_frame, textvariable=self.door_status_text, 
                                 font=('Helvetica', 14, 'bold'), foreground=self.door_status_color)
        self.door_label.pack()

        # Control frame
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=5)

        # Add user section
        add_user_frame = ttk.Frame(control_frame)
        add_user_frame.pack(side=tk.LEFT, padx=5)
        self.add_btn = ttk.Button(add_user_frame, text="Add User", command=self.start_add_user)
        self.add_btn.pack()

        # Sample count selector
        sample_frame = ttk.Frame(control_frame)
        sample_frame.pack(side=tk.LEFT, padx=5)
        ttk.Label(sample_frame, text="Samples:").pack()
        self.sample_var = tk.StringVar(value=str(self.config['sample_count']))
        self.sample_selector = ttk.Combobox(sample_frame, textvariable=self.sample_var, 
                                          values=["25", "50", "75", "100"], width=5)
        self.sample_selector.pack()
        self.sample_selector.bind("<<ComboboxSelected>>", self.update_sample_count)

        # Delete user section
        delete_frame = ttk.Frame(control_frame)
        delete_frame.pack(side=tk.RIGHT, padx=5)
        ttk.Label(delete_frame, text="Delete User:").pack()
        self.user_var = tk.StringVar()
        self.user_dropdown = ttk.Combobox(delete_frame, textvariable=self.user_var, 
                                        values=list(self.name_map.values()), width=15)
        self.user_dropdown.pack()
        self.delete_btn = ttk.Button(delete_frame, text="Delete", command=self.delete_user)
        self.delete_btn.pack(pady=5)

        # Status bar
        self.status_bar = ttk.Label(main_frame, relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.pack(fill=tk.X, pady=5)

    def update_door_status(self, recognized_name):
        current_time = time.time()
        
        if recognized_name == "Unknown":
            self.recognition_start_time = None
            self.last_recognized_name = None
            if self.door_open:
                self.door_open = False
                self.door_status_text.set("Door Status: LOCKED")
                self.door_status_color = "red"
                self.door_label.config(foreground=self.door_status_color)
            return
        
        if recognized_name != self.last_recognized_name:
            self.recognition_start_time = current_time
            self.last_recognized_name = recognized_name
            self.door_open = False
            self.door_status_text.set(f"Recognized: {recognized_name} (0.0s)")
            self.door_status_color = "orange"
            self.door_label.config(foreground=self.door_status_color)
        else:
            recognition_duration = current_time - self.recognition_start_time
            if recognition_duration >= self.config['required_recognition_time']:
                if not self.door_open:
                    self.door_open = True
                    self.door_status_text.set(f"Door Status: OPEN for {recognized_name}")
                    self.door_status_color = "green"
                    self.door_label.config(foreground=self.door_status_color)
                    self.show_notification("Door Access", f"Door opened for {recognized_name}")
            else:
                self.door_status_text.set(f"Recognized: {recognized_name} ({recognition_duration:.1f}s)")
                self.door_status_color = "orange"
                self.door_label.config(foreground=self.door_status_color)

    def update_sample_count(self, event=None):
        try:
            self.config['sample_count'] = int(self.sample_var.get())
        except ValueError:
            self.sample_var.set(str(self.config['sample_count']))

    def setup_video(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error", "Cannot open webcam")
            self.master.destroy()
            return
        self.video_update()

    def video_update(self):
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, self.config['video_size'])
            faces = self.detect_faces(frame)

            if self.is_sampling and self.sample_progress < self.config['sample_count']:
                for (x, y, w, h) in faces:
                    if w > self.config['min_face_size']:
                        face_img = frame[y:y+h, x:x+w]
                        face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                        self.recognizer_cnn.add_sample(face_rgb, self.current_user_id)
                        self.sample_progress += 1
                        break

                cv2.putText(frame, f"Sample {self.sample_progress}/{self.config['sample_count']}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

                if self.sample_progress >= self.config['sample_count']:
                    self.recognizer_cnn.train()
                    if len(set(self.recognizer_cnn.labels)) < 2:
                        self.status_bar['text'] = f"{self.sample_name} added. Add at least one more person to start recognition."
                    else:
                        self.save_data()
                        self.show_notification("Training Complete", f"{self.sample_name} added!")
                        self.status_bar['text'] = f"{self.sample_name} added successfully!"
                    self.user_dropdown['values'] = list(set(self.recognizer_cnn.name_map.values()))
                    self.user_var.set('')
                    self.is_sampling = False
            else:
                current_name = "Unknown"
                for (x, y, w, h) in faces:
                    face_img = frame[y:y+h, x:x+w]
                    face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                    try:
                        label, confidence = self.recognizer_cnn.predict(face_rgb, threshold=self.config['confidence_threshold'])
                        name = self.name_map.get(str(label), "Unknown") if label != "Unknown" else "Unknown"
                        current_name = name

                        if name == "Unknown" and confidence > 10:
                            timestamp = int(time.time())
                            os.makedirs("unknown_faces", exist_ok=True)
                            cv2.imwrite(f"unknown_faces/unknown_{timestamp}.jpg", face_img)

                    except Exception as e:
                        name, confidence = "Unknown", 0.0

                    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(frame, f"{name} {confidence:.1f}%", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                
                self.update_door_status(current_name)

            self.display_frame(frame)
        self.master.after(10, self.video_update)

    def start_add_user(self):
        name = simpledialog.askstring("New User", "Enter user name:")
        if name:
            self.current_user_id = max([int(k) for k in self.name_map.keys()] + [0]) + 1
            self.sample_progress = 0
            self.sample_name = name
            self.name_map[str(self.current_user_id)] = name
            self.is_sampling = True
            self.status_bar['text'] = f"Capturing samples for {name}..."

    def delete_user(self):
        selected_name = self.user_var.get()
        if not selected_name:
            messagebox.showwarning("Select User", "Please select a user to delete.")
            return

        user_id = None
        for k, v in self.name_map.items():
            if v == selected_name:
                user_id = int(k)
                break

        if user_id is None:
            messagebox.showerror("User Not Found", "User not found in name map.")
            return

        indices_to_keep = [i for i, label in enumerate(self.recognizer_cnn.labels) if label != user_id]
        self.recognizer_cnn.embeddings = [self.recognizer_cnn.embeddings[i] for i in indices_to_keep]
        self.recognizer_cnn.labels = [self.recognizer_cnn.labels[i] for i in indices_to_keep]

        del self.name_map[str(user_id)]

        if self.recognizer_cnn.embeddings:
            self.recognizer_cnn.train()
        else:
            self.recognizer_cnn.classifier = SVC(kernel='linear', probability=True)

        self.save_data()
        self.user_dropdown['values'] = list(self.name_map.values())
        self.user_var.set("")
        self.status_bar['text'] = f"{selected_name} deleted successfully!"
        self.show_notification("User Deleted", f"{selected_name}'s data has been removed.")

    def detect_faces(self, frame):
        img = letterbox(frame, self.yolo_stride, stride=self.yolo_stride, auto=True)[0]
        img = img.transpose((2, 0, 1))[::-1]
        img = np.ascontiguousarray(img)
        img_tensor = torch.from_numpy(img).to(self.device)
        img_tensor = img_tensor.float() / 255.0
        if img_tensor.ndimension() == 3:
            img_tensor = img_tensor.unsqueeze(0)
        pred = self.yolo_model(img_tensor)
        pred = non_max_suppression(pred, conf_thres=0.3, iou_thres=0.45)
        faces = []
        for det in pred:
            if len(det):
                det[:, :4] = scale_coords(img_tensor.shape[2:], det[:, :4], frame.shape).round()
                for *xyxy, conf, cls in det:
                    x1, y1, x2, y2 = map(int, xyxy)
                    w, h = x2 - x1, y2 - y1
                    if w > self.config['min_face_size'] and h > self.config['min_face_size']:
                        faces.append((x1, y1, w, h))
        return faces

    def display_frame(self, frame):
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

    def show_notification(self, title, message):
        try:
            notification.notify(title=title, message=message, timeout=5)
        except:
            pass

    def save_data(self):
        with open('names.json', 'w') as f:
            json.dump(self.name_map, f)
        joblib.dump(self.recognizer_cnn.classifier, 'svm_model.pkl')
        np.save('embeddings.npy', self.recognizer_cnn.embeddings)
        np.save('labels.npy', self.recognizer_cnn.labels)

    def load_data(self):
        if os.path.exists('names.json') and os.path.getsize('names.json') > 0:
            try:
                with open('names.json', 'r') as f:
                    self.name_map = json.load(f)
            except json.JSONDecodeError:
                logging.warning("names.json is corrupted or empty. Resetting name map.")
                self.name_map = {}
        if os.path.exists('svm_model.pkl'):
            self.recognizer_cnn.classifier = joblib.load('svm_model.pkl')
        if os.path.exists('embeddings.npy') and os.path.exists('labels.npy'):
            self.recognizer_cnn.embeddings = np.load('embeddings.npy', allow_pickle=True).tolist()
            self.recognizer_cnn.labels = np.load('labels.npy', allow_pickle=True).tolist()
        self.user_dropdown['values'] = list(self.name_map.values())

    def on_closing(self):
        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.master.destroy()

def main():
    root = tk.Tk()
    app = FaceRecognitionSystem(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

if __name__ == '__main__':
    main()