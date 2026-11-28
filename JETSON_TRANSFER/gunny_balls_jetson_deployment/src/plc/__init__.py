"""
PLC Communication Subsystem for Gunny Balls Jetson Vision Pipeline.
Provides non-blocking, decoupled, versioned communication with industrial PLCs.
"""

from .data_contract import DetectionDataContract, BallDetectionItem
from .plc_interface import PLCClientInterface, PLCConnectionStatus
from .plc_client import NonBlockingPLCManager, create_plc_manager
from .mock_client import MockPLCClient
from .plc_trigger import PLCTrigger

__all__ = [
    "DetectionDataContract",
    "BallDetectionItem",
    "PLCClientInterface",
    "PLCConnectionStatus",
    "NonBlockingPLCManager",
    "create_plc_manager",
    "MockPLCClient",
    "PLCTrigger",
]

