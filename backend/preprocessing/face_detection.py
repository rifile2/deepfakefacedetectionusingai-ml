import cv2
import os
import numpy as np
from mtcnn import MTCNN


def detect_and_extract_faces(image_path, output_folder, min_face_size=80):
    """
    Detect faces in image and save cropped faces
    """
    detector = MTCNN()
    image = cv2.imread(image_path)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = detector.detect_faces(rgb_image)
    os.makedirs(output_folder, exist_ok=True)
    face_count = 0

    for detection in result:
        x, y, w, h = detection['box']
        confidence = detection['confidence']
        if confidence > 0.9 and w > min_face_size and h > min_face_size:
            padding = 20
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(image.shape[1], x + w + padding)
            y2 = min(image.shape[0], y + h + padding)

            face = image[y1:y2, x1:x2]
            face_resized = cv2.resize(face, (224, 224))
            face_path = os.path.join(output_folder, f"face_{face_count}.jpg")
            cv2.imwrite(face_path, face_resized)
            print(f"  Face {face_count} saved at {face_path}")
            face_count += 1

    print(f"Processed {image_path} - Faces detected and saved: {face_count}")
    return face_count


def process_extracted_frames(frames_folder, faces_folder):
    """
    Process all extracted frames to detect faces
    """
    for label in ["real", "fake"]:
        input_path = os.path.join(frames_folder, label)
        output_path = os.path.join(faces_folder, label)

        if not os.path.exists(input_path):
            continue

        for video_folder in os.listdir(input_path):
            video_path = os.path.join(input_path, video_folder)
            face_output_path = os.path.join(output_path, video_folder)

            print(f"Processing video folder: {video_folder}")

            if os.path.isdir(video_path):
                os.makedirs(face_output_path, exist_ok=True)

                for frame_file in os.listdir(video_path):
                    frame_path = os.path.join(video_path, frame_file)
                    frame_name = os.path.splitext(frame_file)[0]
                    face_folder = os.path.join(face_output_path, frame_name)

                    face_count = detect_and_extract_faces(frame_path, face_folder)
                    print(f"Detected {face_count} faces in {frame_path}")

            print(f"Completed processing video folder: {video_folder}")


if __name__ == "__main__":
    frames_folder = "dataset/frames"
    faces_folder = "dataset/faces"
    process_extracted_frames(frames_folder, faces_folder)
