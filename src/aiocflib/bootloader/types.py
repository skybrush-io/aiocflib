"""Enumeration types related to the bootloader of the Crazyflie."""

from enum import IntEnum
from typing import Protocol, TypeAlias, runtime_checkable

__all__ = (
    "BootloaderCommand",
    "BootloaderProtocolVersion",
    "ProgressHandler",
    "TQDMStyleProgresdhandler",
    "CallableProgressHandler",
)


class BootloaderCommand(IntEnum):
    """Enum describing the commands that the Crazyflie or its bootloader
    handles on the LINK_CONTROL CRTP port, channel 3 (bootloader).

    Commands 0x10 - 0x2F are responded to only when the Crazyflie is in
    bootloader mode. All other commands are responded to only when the
    Crazyflie is in firmware mode.

    Commands 0x20 - 0x23 exist only from bootloader protocol version 0x11.
    ``SET_BROADCAST_ADDRESS`` and ``SET_CHANNEL`` are handled by the nRF51
    target only.
    """

    SHUTDOWN = 0x01
    SUSPEND = 0x02
    RESUME = 0x03
    GET_BATTERY_VOLTAGE = 0x04

    GET_TARGET_INFO = 0x10
    SET_ADDRESS = 0x11
    GET_MAPPING = 0x12
    LOAD_BUFFER = 0x14
    READ_BUFFER = 0x15
    WRITE_FLASH = 0x18
    READ_FLASH = 0x1C

    PAGE_CRC = 0x20
    SET_BROADCAST_ADDRESS = 0x21
    RANGE_CRC = 0x22
    SET_CHANNEL = 0x23

    RESET = 0xF0
    RESET_INIT = 0xFF


class BootloaderProtocolVersion(IntEnum):
    """Enum describing the protocol versions that the bootloader reports in
    its response to ``GET_TARGET_INFO``.

    Version 0x11 keeps every command of version 0x10 unchanged and adds the
    ``PAGE_CRC``, ``RANGE_CRC``, ``SET_BROADCAST_ADDRESS`` and ``SET_CHANNEL``
    commands. Bitcraze released it in October 2026, in both the STM32 and the
    nRF51 bootloader.
    """

    CF1_V0 = 0x00
    CF1_V1 = 0x01
    CF2 = 0x10
    CF2_V1 = 0x11
    UNKNOWN = 0xFF

    @classmethod
    def from_byte(cls, value: int) -> "BootloaderProtocolVersion":
        """Returns the protocol version for the given byte from a
        ``GET_TARGET_INFO`` response, or ``UNKNOWN`` if this library does not
        know the version.
        """
        try:
            return cls(value)
        except ValueError:
            return cls.UNKNOWN

    @property
    def description(self) -> str:
        """Returns a human-readable description of the bootloader protocol
        version.
        """
        return _bootloader_protocol_descriptions.get(self, "Unknown")

    @property
    def has_crc_commands(self) -> bool:
        """Returns whether the bootloader handles the ``PAGE_CRC`` and
        ``RANGE_CRC`` commands with this protocol version.
        """
        return self is BootloaderProtocolVersion.CF2_V1

    @property
    def is_cf2(self) -> bool:
        """Returns whether this protocol version corresponds to a Crazyflie
        2.x instance.
        """
        return self in (BootloaderProtocolVersion.CF2, BootloaderProtocolVersion.CF2_V1)


_bootloader_protocol_descriptions = {
    BootloaderProtocolVersion.CF1_V0: "Crazyflie Nano Quadcopter (1.0)",
    BootloaderProtocolVersion.CF1_V1: "Crazyflie Nano Quadcopter (1.0)",
    BootloaderProtocolVersion.CF2: "Crazyflie 2.0",
    BootloaderProtocolVersion.CF2_V1: "Crazyflie 2.0 (with CRC and broadcast commands)",
}


class CallableProgressHandler(Protocol):
    """Protocol for progress handler functions in BootloaderTarget_."""

    def __call__(self, /, count: int) -> None:
        """Method that must be implemented by progress handler functions.

        Parameters:
            count: the number of bytes that have been processed so far
        """
        ...


@runtime_checkable
class TQDMStyleProgresdhandler(Protocol):
    """Protocol for progress handler functions in BootloaderTarget_ that are
    compatible with the `tqdm` library.
    """

    def reset(self, /, count: int) -> None:
        """Method that must be implemented by progress handler functions.

        Parameters:
            count: the total number of bytes to process
        """
        ...

    def update(self, /, count: int) -> None:
        """Method that must be implemented by progress handler functions.

        Parameters:
            count: the number of bytes that have been processed so far
        """
        ...


ProgressHandler: TypeAlias = CallableProgressHandler | TQDMStyleProgresdhandler
"""Type alias for progress handler functions in BootloaderTarget_"""
