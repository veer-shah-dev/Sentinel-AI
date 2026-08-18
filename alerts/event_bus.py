import queue

class AlertEventBus:
    def __init__(self):
        self.subscribers = []

    def subscribe(self):
        q = queue.Queue()
        self.subscribers.append(q)
        return q

    def publish(self, event):
        for q in self.subscribers:
            q.put(event)


alert_bus = AlertEventBus()
