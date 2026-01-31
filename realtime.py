import socket
import json
import numpy as np

class RealTimeHAR:
    def __init__(self, model, window_size=128, port=5005):
        self.model = model
        self.window = []
        self.window_size = window_size
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))

    def listen_step(self):
        data, _ = self.sock.recvfrom(1024)
        packet = json.loads(data.decode())

        sample = [
            packet.get("ax",0), packet.get("ay",0), packet.get("az",0),
            packet.get("gx",0), packet.get("gy",0), packet.get("gz",0),
            0,0,0
        ]
        self.window.append(sample)

        if len(self.window) == self.window_size:
            x = np.array(self.window).reshape(1,128,9)
            pred = self.model.predict(x, verbose=0)
            label = int(np.argmax(pred))
            self.window = []
            return label
        return None
