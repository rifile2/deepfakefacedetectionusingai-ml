import cv2
import os

def extract_frames_from_video(video_path, output_folder, frame_skip=10):
    """
    Extract frames from a video and save them as images.
    :param video_path: path of input video
    :param output_folder: folder where frames will be saved
    :param frame_skip: save every nth frame (default=10 → save 1 out of 10 frames)
    """
    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    count = 0
    frame_no = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Save only every nth frame
        if frame_no % frame_skip == 0:
            frame_path = os.path.join(output_folder, f"frame_{count}.jpg")
            cv2.imwrite(frame_path, frame)
            count += 1

        frame_no += 1

    cap.release()
    print(f"Extracted {count} frames from {video_path} → {output_folder}")


def process_dataset(video_folder, output_base):
    """
    Process all videos inside real/ and fake/ folders
    """
    for label in ["real", "fake"]:
        input_path = os.path.join(video_folder, label)
        output_path = os.path.join(output_base, label)
        os.makedirs(output_path, exist_ok=True)

        for video_file in os.listdir(input_path):
            video_path = os.path.join(input_path, video_file)
            video_name = os.path.splitext(video_file)[0]
            save_folder = os.path.join(output_path, video_name)
            os.makedirs(save_folder, exist_ok=True)

            extract_frames_from_video(video_path, save_folder)


if __name__ == "__main__":
    dataset_path = "dataset"         #  dataset path
    output_frames = "dataset/frames" # frames will be saved here
    process_dataset(dataset_path, output_frames)
