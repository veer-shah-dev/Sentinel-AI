import cv2


class VideoFileSource:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)

    def read(self):
        success, frame = self.cap.read()
        if not success:
            return None

        return frame

    def release(self):
        self.cap.release()
