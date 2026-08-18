from abc import ABC, abstractmethod

class DetectionResult:
    def __init__(
        self,
        threat: bool,
        threat_type: str = None,
        priority: int = 0,
        annotations: list = None
    ):
        self.threat = threat
        self.threat_type = threat_type
        self.priority = priority
        self.annotations = annotations or []


class BaseDetection(ABC):

    @abstractmethod
    def setup(self):
        """Load models, warm up, allocate memory"""
        pass

    @abstractmethod
    def analyze(self, frame, context) -> DetectionResult | None:
        """Analyze a single frame"""
        pass

    @abstractmethod
    def name(self) -> str:
        pass
