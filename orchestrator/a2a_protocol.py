import json
from typing import Dict, Any

class A2AProtocol:
    """Simple Agent-to-Agent communication protocol stub."""

    def __init__(self):
        self.peers = {}

    def register_peer(self, peer_id: str, metadata: Dict[str, Any] = None):
        self.peers[peer_id] = metadata or {}

    def serialize_message(self, topic: str, payload: Dict[str, Any]) -> str:
        return json.dumps({
            'topic': topic,
            'payload': payload,
        })

    def deserialize_message(self, message: str) -> Dict[str, Any]:
        return json.loads(message)

    def send_message(self, from_peer: str, to_peer: str, topic: str, payload: Dict[str, Any]) -> str:
        message = self.serialize_message(topic, payload)
        return f"{from_peer}-> {to_peer}: {message}"

    def receive_message(self, message: str) -> Dict[str, Any]:
        result = self.deserialize_message(message.split(": ", 1)[-1])
        return result
