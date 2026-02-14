import cv2
import os
import numpy as np
import face_recognition

DATA_DIR = "face_data"
os.makedirs(DATA_DIR, exist_ok=True)

def capture_face(name: str):
    """
    Captures a face from the webcam and saves it as a color image.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam.")
        return False

    print("📸 Press SPACE to capture your face, ESC to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read from webcam.")
            break

        cv2.imshow("Register Face", frame)

        if cv2.getWindowProperty("Register Face", cv2.WND_PROP_VISIBLE) < 1:
            cap.release()
            cv2.destroyAllWindows()
            return False

        key = cv2.waitKey(1) & 0xFF

        if key in (27, ord("q"), ord("Q")):  # ESC / Q
            cap.release()
            cv2.destroyAllWindows()
            return False
        elif key == 32:  # SPACE
            # Save color image
            file_path = os.path.join(DATA_DIR, f"{name}.jpg")
            cv2.imwrite(file_path, frame)
            print(f"✅ Saved face image: {file_path}")
            cap.release()
            cv2.destroyAllWindows()
            return True

def register_face():
    name = input("Enter your name: ").strip()
    if not name:
        print("❌ Name cannot be empty.")
        return

    if capture_face(name):
        print("✅ Face registration successful!")
    else:
        print("⚠️ Face registration cancelled.")

def load_known_faces():
    """
    Loads all registered faces and returns their encodings and names.
    """
    known_encodings = []
    known_names = []

    for file_name in os.listdir(DATA_DIR):
        if file_name.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(DATA_DIR, file_name)
            img = cv2.imread(path)
            if img is None:
                print(f"⚠️ Skipping unreadable image: {file_name}")
                continue

            # Convert to RGB and ensure proper memory layout
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            rgb_img = np.ascontiguousarray(rgb_img, dtype=np.uint8)

            # Detect face encodings
            encodings = face_recognition.face_encodings(rgb_img)
            if encodings:
                known_encodings.append(encodings[0])
                name = os.path.splitext(file_name)[0]
                known_names.append(name)
                print(f"✅ Loaded {name}")
            else:
                print(f"⚠️ No face detected in {file_name}")

    return known_encodings, known_names

def recognize_faces():
    """
    Runs real-time face recognition from webcam.
    """
    print("🎥 Starting real-time face recognition...")
    known_encodings, known_names = load_known_faces()

    if not known_encodings:
        print("⚠️ No registered faces found. Register a face first.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read frame from webcam.")
            break

        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        rgb_small_frame = np.ascontiguousarray(rgb_small_frame, dtype=np.uint8)

        # Detect faces
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(known_encodings, face_encoding)
            name = "Unknown"

            face_distances = face_recognition.face_distance(known_encodings, face_encoding)
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_names[best_match_index]

            # Scale coordinates back to original frame size
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            # Draw bounding box and label
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)

        cv2.imshow("Face Recognition", frame)
        if cv2.getWindowProperty("Face Recognition", cv2.WND_PROP_VISIBLE) < 1:
            break

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):  # ESC / Q to exit
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("1️⃣ Register your face")
    print("2️⃣ Recognize faces in real-time")
    choice = input("Choose (1 or 2): ").strip()

    if choice == "1":
        register_face()
    elif choice == "2":
        recognize_faces()
    else:
        print("❌ Invalid choice.")
