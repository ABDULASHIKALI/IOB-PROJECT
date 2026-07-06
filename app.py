import tkinter as tk
from tkinter import messagebox, ttk
import cv2
import numpy as np
import json
import os
from PIL import Image, ImageTk, ImageEnhance
from mtcnn import MTCNN
from keras_facenet import FaceNet
import mediapipe as mp
import random
import time

# Initialize Mediapipe Hand Tracking
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Initialize MTCNN and FaceNet
detector = MTCNN()
embedder = FaceNet()

# Database files
USER_DB = "face_database.json"
USER_CREDENTIALS = "user_credentials.json"

# Load or initialize databases
if os.path.exists(USER_DB):
    with open(USER_DB, "r") as f:
        user_data = json.load(f)
else:
    user_data = {}

if os.path.exists(USER_CREDENTIALS):
    with open(USER_CREDENTIALS, "r") as f:
        credentials = json.load(f)
else:
    credentials = {}

def extract_face_embedding(image):
    try:
        faces = detector.detect_faces(image)
        if len(faces) == 0:
            return None
        x, y, width, height = faces[0]['box']
        face = image[y:y+height, x:x+width]
        face = cv2.resize(face, (160, 160))
        face = np.expand_dims(face, axis=0)
        embedding = embedder.embeddings(face)[0]
        return embedding / np.linalg.norm(embedding)
    except Exception:
        return None

def authenticate_user(embedding):
    if not user_data:
        return None, float("inf")
    min_dist = float("inf")
    identity = "Unknown"
    for user, embeddings in user_data.items():
        for stored_embedding in embeddings:
            stored_embedding = np.array(stored_embedding)
            dist = np.linalg.norm(embedding - stored_embedding)
            if dist < min_dist:
                min_dist = dist
                identity = user
    return identity, min_dist

class BankApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Indian Overseas Bank")
        self.root.geometry("600x500")

        # Load and set background image with error handling and full sizing
        try:
            self.bg_image = Image.open(r"G:\python programs\project\static\bg.jpg")
            # Force resize to match window dimensions
            self.bg_image = self.bg_image.resize((1300, 700), Image.Resampling.LANCZOS)
            self.bg_photo = ImageTk.PhotoImage(self.bg_image)
            self.bg_label = tk.Label(self.root, image=self.bg_photo)
            self.bg_label.place(x=0, y=0, relwidth=1, relheight=1)  # Ensure it fills the entire window
        except FileNotFoundError:
            print("Error: Background image 'G:\\python programs\project\static\bg.jpg' not found.")
            self.bg_label = tk.Label(self.root, bg="lightgray")  # Fallback background
            self.bg_label.place(x=0, y=0, relwidth=1, relheight=1)
        except Exception as e:
            print(f"Error loading background image: {e}")
            self.bg_label = tk.Label(self.root, bg="lightgray")  # Fallback background
            self.bg_label.place(x=0, y=0, relwidth=1, relheight=1)

        # Load logo with error handling
        try:
            self.logo_image = Image.open(r"G:\python programs\project\static\indian-overseas-bank-logo-png_seeklogo-423270.png.jpg")
            self.logo_image = self.logo_image.resize((100, 100), Image.Resampling.LANCZOS)
            self.logo_photo = ImageTk.PhotoImage(self.logo_image)
        except FileNotFoundError:
            print("Error: Logo image not found.")
            self.logo_photo = None
        except Exception as e:
            print(f"Error loading logo image: {e}")
            self.logo_photo = None

        self.show_login_page()

    def show_login_page(self):
        for widget in self.root.winfo_children():
            if widget != self.bg_label:
                widget.destroy()

        # Header
        header_frame = tk.Frame(self.root, bg="white")
        header_frame.place(relx=0.5, rely=0.1, anchor=tk.CENTER, width=400, height=80)

        # Use logo if available
        if self.logo_photo:
            logo_label = tk.Label(header_frame, image=self.logo_photo, bg="white")
            logo_label.pack(side=tk.LEFT, padx=10)
        else:
            logo_label = tk.Label(header_frame, text="Logo Missing", bg="white", fg="red")
            logo_label.pack(side=tk.LEFT, padx=10)

        title_frame = tk.Frame(header_frame, bg="white")
        title_frame.pack(side=tk.LEFT, fill=tk.Y)

        title_label = tk.Label(title_frame, text="Indian Overseas Bank", font=("Times New Roman", 24, "bold"), fg="blue", bg="white")
        title_label.pack()
        subtitle_label = tk.Label(title_frame, text="Good people to grow with", font=("Times New Roman", 14, "italic"), fg="#555", bg="white")
        subtitle_label.pack()

        # Login box
        login_frame = tk.Frame(self.root, bg="white", bd=2, relief=tk.SOLID)
        login_frame.place(relx=0.5, rely=0.5, anchor=tk.CENTER, width=350, height=250)

        tk.Label(login_frame, text="Login", font=("Times New Roman", 18, "bold"), bg="white").pack(pady=20)

        user_frame = tk.Frame(login_frame, bg="white")
        user_frame.pack(fill=tk.X, padx=30, pady=10)
        tk.Label(user_frame, text="User ID:", font=("Times New Roman", 14), bg="white", width=10, anchor="w").pack(side=tk.LEFT)
        self.user_entry = tk.Entry(user_frame, font=("Times New Roman", 14), width=25)
        self.user_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)

        pass_frame = tk.Frame(login_frame, bg="white")
        pass_frame.pack(fill=tk.X, padx=30, pady=10)
        tk.Label(pass_frame, text="Password:", font=("Times New Roman", 14), bg="white", width=10, anchor="w").pack(side=tk.LEFT)
        self.pass_entry = tk.Entry(pass_frame, font=("Times New Roman", 14), show="*", width=25)
        self.pass_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)

        tk.Button(login_frame, text="Login", font=("Times New Roman", 14), bg="#4CAF50", fg="white", command=self.handle_login, width=15).pack(pady=20)
        tk.Button(login_frame, text="New user? Register here", font=("Times New Roman", 12), fg="#2196F3", bg="white", bd=0, command=self.show_register_page).pack(pady=10)

    def show_register_page(self):
        for widget in self.root.winfo_children():
            if widget != self.bg_label:
                widget.destroy()
 
        # Header
        header_frame = tk.Frame(self.root, bg="white")
        header_frame.place(relx=0.5, rely=0.1, anchor=tk.CENTER, width=400, height=80)

        if self.logo_photo:
            logo_label = tk.Label(header_frame, image=self.logo_photo, bg="white")
            logo_label.pack(side=tk.LEFT, padx=10)
        else:
            logo_label = tk.Label(header_frame, text="Logo Missing", bg="white", fg="red")
            logo_label.pack(side=tk.LEFT, padx=10)

        title_frame = tk.Frame(header_frame, bg="white")
        title_frame.pack(side=tk.LEFT, fill=tk.Y)

        title_label = tk.Label(title_frame, text="Indian Overseas Bank", font=("Times New Roman", 24, "bold"), fg="blue", bg="white")
        title_label.pack()
        subtitle_label = tk.Label(title_frame, text="Good people to grow with", font=("Times New Roman", 14, "italic"), fg="#555", bg="white")
        subtitle_label.pack()

        # Register box (increased size to ensure visibility)
        register_frame = tk.Frame(self.root, bg="white", bd=2, relief=tk.SOLID)
        register_frame.place(relx=0.5, rely=0.5, anchor=tk.CENTER, width=400, height=450)  # Increased size

        tk.Label(register_frame, text="Register", font=("Times New Roman", 18, "bold"), bg="white").pack(pady=20)

        acc_frame = tk.Frame(register_frame, bg="white")
        acc_frame.pack(fill=tk.X, padx=40, pady=15)  # Increased padding
        tk.Label(acc_frame, text="Account No:", font=("Times New Roman", 14), bg="white", width=15, anchor="w").pack(side=tk.LEFT)
        self.acc_entry = tk.Entry(acc_frame, font=("Times New Roman", 14), width=30)  # Increased width
        self.acc_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)

        user_frame = tk.Frame(register_frame, bg="white")
        user_frame.pack(fill=tk.X, padx=40, pady=15)  # Increased padding
        tk.Label(user_frame, text="User ID:", font=("Times New Roman", 14), bg="white", width=15, anchor="w").pack(side=tk.LEFT)
        self.reg_user_entry = tk.Entry(user_frame, font=("Times New Roman", 14), width=30)  # Increased width
        self.reg_user_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)

        pass_frame = tk.Frame(register_frame, bg="white")
        pass_frame.pack(fill=tk.X, padx=40, pady=15)  # Increased padding
        tk.Label(pass_frame, text="Password:", font=("Times New Roman", 14), bg="white", width=15, anchor="w").pack(side=tk.LEFT)
        self.reg_pass_entry = tk.Entry(pass_frame, font=("Times New Roman", 14), show="*", width=30)  # Increased width
        self.reg_pass_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)

        confirm_frame = tk.Frame(register_frame, bg="white")
        confirm_frame.pack(fill=tk.X, padx=40, pady=15)  # Increased padding
        tk.Label(confirm_frame, text="Confirm Password:", font=("Times New Roman", 14), bg="white", width=15, anchor="w").pack(side=tk.LEFT)
        self.confirm_pass_entry = tk.Entry(confirm_frame, font=("Times New Roman", 14), show="*", width=30)  # Increased width
        self.confirm_pass_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)

        tk.Button(register_frame, text="Register", font=("Times New Roman", 14), bg="#007BFF", fg="white", command=self.handle_register, width=15).pack(pady=20)
        tk.Button(register_frame, text="Back to Login", font=("Times New Roman", 12), fg="#2196F3", bg="white", bd=0, command=self.show_login_page).pack(pady=10)

    def handle_login(self):
        user_id = self.user_entry.get()
        password = self.pass_entry.get()

        if user_id in credentials and credentials[user_id]['password'] == password:
            self.current_user = user_id
            self.show_auth_window()
        else:
            messagebox.showerror("Error", "Invalid credentials")

    def handle_register(self):
        account_no = self.acc_entry.get()
        user_id = self.reg_user_entry.get()
        password = self.reg_pass_entry.get()
        confirm_password = self.confirm_pass_entry.get()

        if password != confirm_password:
            messagebox.showerror("Error", "Passwords do not match")
            return
        if user_id in credentials:
            messagebox.showerror("Error", "User ID already exists")
            return

        self.pending_user = {'account_no': account_no, 'user_id': user_id, 'password': password}
        self.show_register_window()

    def show_auth_window(self):
        auth_window = tk.Toplevel(self.root)
        auth_window.title("Authentication")
        auth_window.geometry("600x500")

        bg_label = tk.Label(auth_window, image=self.bg_photo)
        bg_label.place(x=0, y=0, relwidth=1, relheight=1)  # Ensure full window coverage

        tk.Label(auth_window, text="Authentication", font=("Times New Roman", 18, "bold"), bg="white", fg="#007BFF").place(relx=0.5, rely=0.05, anchor=tk.CENTER)

        video_label = tk.Label(auth_window, bg="white")
        video_label.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

        message_label = tk.Label(auth_window, text="", font=("Times New Roman", 14), bg="white", fg="green")
        message_label.place(relx=0.5, rely=0.85, anchor=tk.CENTER)

        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        if not ret:
            message_label.config(text="Failed to open camera", fg="red")
            return
        h, w, _ = frame.shape

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 2
        thickness = 5
        digit_positions = [(100, 200), (200, 200), (300, 200), (400, 200)]

        def generate_new_captcha():
            target_text = str(random.randint(1000, 9999))
            digit_masks = []
            colored_masks = []
            for i, digit in enumerate(target_text):
                temp_img = np.zeros((h, w, 3), dtype=np.uint8)
                x, y = digit_positions[i]
                cv2.putText(temp_img, digit, (x, y), font, font_scale, (255, 255, 255), thickness)
                digit_mask = cv2.cvtColor(temp_img, cv2.COLOR_BGR2GRAY) > 0
                digit_masks.append(digit_mask)
                colored_masks.append(np.zeros_like(digit_mask, dtype=bool))
            return target_text, digit_masks, colored_masks

        def draw_digit_with_mask(frame, digit, position, digit_mask, colored_mask):
            x, y = position
            (text_width, text_height), _ = cv2.getTextSize(digit, font, font_scale, thickness)
            if x < 0 or y < 0 or x + text_width > frame.shape[1] or y > frame.shape[0]:
                return
            cv2.putText(frame, digit, (x, y), font, font_scale, (255, 0, 0), thickness)
            if colored_mask.any():
                temp_frame = frame.copy()
                cv2.putText(temp_frame, digit, (x, y), font, font_scale, (0, 255, 0), thickness)
                mask_region = digit_mask & colored_mask
                frame[mask_region] = temp_frame[mask_region]

        face_authenticated = False
        THRESHOLD = 0.8
        target_text, digit_masks, colored_masks = generate_new_captcha()
        current_digit_index = 0
        start_time = time.time()
        time_limit = 25

        def update_frame():
            nonlocal face_authenticated, current_digit_index, start_time, target_text, digit_masks, colored_masks
            ret, frame = cap.read()
            if not ret:
                return

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            elapsed_time = time.time() - start_time
            remaining_time = max(0, int(time_limit - elapsed_time))

            if not face_authenticated:
                embedding = extract_face_embedding(frame)
                if embedding is not None:
                    identity, min_dist = authenticate_user(embedding)
                    if min_dist < THRESHOLD and identity == self.current_user:
                        face_authenticated = True
                        message_label.config(text=f"Welcome, {identity}! Trace the digits.", fg="green")
                    else:
                        message_label.config(text="Face not recognized", fg="red")
            else:
                cv2.putText(frame, f"Time left: {remaining_time}s", (10, 50), font, 1, (0, 0, 255), 3)

                results = hands.process(rgb_frame)
                index_tip = None
                brush_radius = 8

                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                        index_tip = (
                            int(hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].x * w),
                            int(hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].y * h)
                        )

                for i in range(current_digit_index + 1):
                    x, y = digit_positions[i]
                    if index_tip and elapsed_time <= time_limit:
                        cv2.circle(frame, index_tip, brush_radius, (255, 255, 0), 2)
                        brush_mask = np.zeros((h, w), dtype=np.uint8)
                        cv2.circle(brush_mask, index_tip, brush_radius, 255, -1)
                        brush_mask = brush_mask > 0
                        intersection = brush_mask & digit_masks[i]
                        colored_masks[i] |= intersection

                    draw_digit_with_mask(frame, target_text[i], (x, y), digit_masks[i], colored_masks[i])

                    if i == current_digit_index and np.sum(colored_masks[i]) >= 0.95 * np.sum(digit_masks[i]):
                        current_digit_index += 1

                if current_digit_index >= 4:
                    message_label.config(text="CAPTCHA Success!", fg="green")
                    cap.release()
                    auth_window.destroy()
                    self.show_home_page()
                    return
                elif elapsed_time > time_limit:
                    message_label.config(text="Time's up! Try again.", fg="red")
                    target_text, digit_masks, colored_masks = generate_new_captcha()
                    current_digit_index = 0
                    start_time = time.time()

            frame = cv2.resize(frame, (500, 375))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)
            imgtk = ImageTk.PhotoImage(image=img)
            video_label.imgtk = imgtk
            video_label.configure(image=imgtk)

            if auth_window.winfo_exists():
                video_label.after(10, update_frame)

        update_frame()

    def show_register_window(self):
        reg_window = tk.Toplevel(self.root)
        reg_window.title("Face Capture")
        reg_window.geometry("600x500")

        bg_label = tk.Label(reg_window, image=self.bg_photo)
        bg_label.place(x=0, y=0, relwidth=1, relheight=1)  # Ensure full window coverage

        instruction_label = tk.Label(reg_window, text="Capture face without glasses", font=("Times New Roman", 18, "bold"), bg="white", fg="#007BFF")
        instruction_label.place(relx=0.5, rely=0.05, anchor=tk.CENTER)

        video_label = tk.Label(reg_window, bg="white")
        video_label.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

        message_label = tk.Label(reg_window, text="", font=("Times New Roman", 14), bg="white", fg="green")
        message_label.place(relx=0.5, rely=0.85, anchor=tk.CENTER)

        tk.Button(reg_window, text="Save Face", font=("Times New Roman", 14), bg="#007BFF", fg="white", command=lambda: save_face()).place(relx=0.5, rely=0.95, anchor=tk.CENTER)

        cap = cv2.VideoCapture(0)
        first_capture = True

        def update_frame():
            ret, frame = cap.read()
            if not ret:
                return

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (500, 375))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)
            imgtk = ImageTk.PhotoImage(image=img)
            video_label.imgtk = imgtk
            video_label.configure(image=imgtk)

            if reg_window.winfo_exists():
                video_label.after(10, update_frame)

        def save_face():
            nonlocal first_capture
            ret, frame = cap.read()
            if not ret:
                message_label.config(text="Failed to capture frame", fg="red")
                return

            embedding = extract_face_embedding(frame)
            if embedding is None:
                message_label.config(text="No face detected", fg="red")
                return

            if first_capture:
                self.embedding1 = embedding.tolist()
                first_capture = False
                instruction_label.config(text="Capture face with glasses (if any)")
                message_label.config(text="First capture successful", fg="green")
            else:
                user_id = self.pending_user['user_id']
                user_data[user_id] = [self.embedding1, embedding.tolist()]
                with open(USER_DB, "w") as f:
                    json.dump(user_data, f)

                credentials[user_id] = {'account_no': self.pending_user['account_no'], 'password': self.pending_user['password']}
                with open(USER_CREDENTIALS, "w") as f:
                    json.dump(credentials, f)

                cap.release()
                reg_window.destroy()
                self.show_login_page()

        update_frame()

    def show_home_page(self):
        for widget in self.root.winfo_children():
            if widget != self.bg_label:
                widget.destroy()

        tk.Label(self.root, text="Welcome to Indian Overseas Bank", font=("Times New Roman", 24, "bold"), bg="white", fg="blue").place(relx=0.5, rely=0.4, anchor=tk.CENTER)
        tk.Button(self.root, text="Logout", font=("Times New Roman", 14), bg="#007BFF", fg="white", command=self.show_login_page).place(relx=0.5, rely=0.6, anchor=tk.CENTER)

if __name__ == "__main__":
    root = tk.Tk()
    app = BankApp(root)
    root.mainloop()