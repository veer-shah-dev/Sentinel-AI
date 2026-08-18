import cv2


class LiveCameraSource:
    def __init__(self, index=0, width=640, height=360):
        self.cap = cv2.VideoCapture("rtsp://:8554/")
        self.width = width
        self.height = height
        self.available = self.cap.isOpened()

        if self.available:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def read(self):
        if not self.available:
            return None

        success, frame = self.cap.read()
        if not success:
            return None

        return frame

    def release(self):
        if self.cap:
            self.cap.release()
