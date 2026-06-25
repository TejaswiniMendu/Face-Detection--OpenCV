import cv2

# 1. Load the pre-trained face detection "cheat sheet" (Haar Cascade)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. Open your computer's webcam (0 is usually the default built-in camera)
video_capture = cv2.VideoCapture(0)

print("Starting video stream... Press 'q' on your keyboard to quit.")

# 3. Start a loop to read the camera feed frame-by-frame
while True:
    # Capture a single frame from the camera
    ret, frame = video_capture.read()
    
    if not ret:
        print("Failed to grab frame. Exiting...")
        break

    # 4. Convert the frame to Grayscale (black and white)
    # Face detection runs much faster and smoother in grayscale
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 5. Detect faces in the grayscale image
    # scaleFactor: How much the image size is reduced at each image scale
    # minNeighbors: How many moving boxes must agree a face is there
    faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    # 6. Draw a green rectangle around every face found
    # (x, y) is the top-left corner; (w, h) is the width and height of the face
    for (x, y, w, h) in faces:
        # cv2.rectangle(image, start_point, end_point, color_in_BGR, thickness)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # 7. Display the live video feed with the rectangles drawn on it
    cv2.imshow('Real-Time Face Detection', frame)

    # 8. Break the loop if the user presses the 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 9. Clean up: Release the camera hardware and close all windows
video_capture.release()
cv2.destroyAllWindows()
print("Camera stream closed successfully.")