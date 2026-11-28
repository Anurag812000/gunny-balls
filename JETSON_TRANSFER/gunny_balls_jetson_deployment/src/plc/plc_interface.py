"""
Abstract PLC Client Interface and Connection Status Definitions.
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Dict, Any
from .data_contract import DetectionDataContract


class PLCConnectionStatus(str, Enum):
    """Lifecycle status states for PLC connection."""
    DISABLED = "DISABLED"
    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    CONNECTED = "CONNECTED"
    SIMULATED = "SIMULATED"
    ERROR = "ERROR"
    TIMEOUT = "TIMEOUT"


class PLCClientInterface(ABC):
    """Abstract interface that all PLC driver adapters must implement."""

    @abstractmethod
    def connect(self) -> bool:
        """Establish physical or network connection to the PLC."""
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """Cleanly terminate communication session."""
        pass

    @abstractmethod
    def is_connected(self) -> bool:
        """Return True if connection is alive and verified."""
        pass

    @abstractmethod
    def send_detection(self, contract: DetectionDataContract) -> bool:
        """Transmit detection data contract to PLC."""
        pass

    @abstractmethod
    def send_heartbeat(self, count: int) -> bool:
        """Send liveness heartbeat / watchdog ping to PLC."""
        pass

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Return diagnostic metrics (packets sent, errors, round-trip latency)."""
        pass
