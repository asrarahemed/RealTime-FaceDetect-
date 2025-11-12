import cv2
import os

# Initialize webcam
video = cv2.VideoCapture(0)

# Load face detection model
facedetect = cv2.CascadeClassifier(r'C:\Users\DELL\Desktop\face reconnigation\haarcascade_frontalface_default.xml')

count = 0
nameID = input("Enter Your Name: ").strip().lower()
path = os.path.join('images', nameID)

# Check if the folder already exists
if os.path.exists(path):
    print("Name already taken.")
    nameID = input("Enter your name again: ").strip().lower()
    path = os.path.join('images', nameID)

# Create a new directory for this person
os.makedirs(path, exist_ok=True)

print("[INFO] Starting image capture. Press 'q' to quit early.")

while True:
    ret, frame = video.read()
    if not ret:
        print("Failed to grab frame from camera.")
        break

    # Convert to grayscale for better detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = facedetect.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        face_img = frame[y:y+h, x:x+w]
        img_name = os.path.join(path, f"{count}.jpg")
        cv2.imwrite(img_name, face_img)
        print(f"Creating image {img_name}")

        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("Face Capture", frame)

    # Stop if 'q' pressed or 500 images captured
    if cv2.waitKey(1) & 0xFF == ord('q') or count >= 500:
        print("[INFO] Image capture complete.")
        break

# Cleanup
video.release()
cv2.destroyAllWindows()
