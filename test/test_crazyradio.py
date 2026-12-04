"""Tests for the low-level Crazyradio driver, using a fake USB device."""

from array import array
from collections import deque
from types import SimpleNamespace

from pytest import fixture

from aiocflib.drivers import crazyradio as cr
from aiocflib.drivers.crazyradio import (
    Crazyradio,
    CrazyradioConfigurationRequest,
    RadioConfiguration,
)
from aiocflib.utils.addressing import CrazyradioDataRate
from aiocflib.utils.usb import USBError

Request = CrazyradioConfigurationRequest

ADDRESS_1 = b"\xe7\xe7\xe7\xe7\x01"
ADDRESS_2 = b"\xe7\xe7\xe7\xe7\x02"
BROADCAST_ADDRESS = b"\xff\xe7\xe7\xe7\xe7"


@fixture(autouse=True)
def use_pyusb1(monkeypatch):
    monkeypatch.setattr(cr, "is_pyusb1", True)


class FakeUSBDevice:
    """Fake pyusb device that records control transfers and bulk writes, and
    returns scripted replies on the bulk IN endpoint.
    """

    def __init__(self, bcd: int = 0x0099):
        """Constructor.

        Parameters:
            bcd: the BCD-encoded firmware version of the device
        """
        self.bcdDevice = bcd
        self.bus = 1
        self.address = id(self) & 0xFF

        self.log: list[tuple] = []
        self.replies: deque[bytes] = deque()
        self.scan_result = b""

    def get_active_configuration(self):
        return SimpleNamespace(bConfigurationValue=1)

    def set_configuration(self, value: int) -> None:
        pass

    def ctrl_transfer(
        self,
        bmRequestType,
        bRequest,
        wValue=0,
        wIndex=0,
        data_or_wLength=None,
        timeout=None,
    ):
        if bmRequestType & 0x80:
            self.log.append(("ctrl_in", bRequest, wValue, wIndex))
            return array("B", self.scan_result)

        self.log.append(
            ("ctrl", bRequest, wValue, wIndex, bytes(data_or_wLength or b""))
        )

    def write(self, endpoint, data, timeout=None) -> None:
        self.log.append(("write", bytes(data)))

    def read(self, endpoint, size, timeout=None):
        self.log.append(("read",))
        if not self.replies:
            raise USBError("Operation timed out")
        return array("B", self.replies.popleft())

    @property
    def writes(self) -> list[bytes]:
        return [entry[1] for entry in self.log if entry[0] == "write"]

    @property
    def reads(self) -> int:
        return sum(1 for entry in self.log if entry[0] == "read")

    def clear_log(self) -> None:
        self.log.clear()


def open_radio(device: FakeUSBDevice) -> Crazyradio:
    """Creates a Crazyradio for the fake device and runs its setup function
    synchronously, without a worker thread.
    """
    radio = Crazyradio(device)
    radio._configure_device()
    return radio


CONFIG_1 = RadioConfiguration(
    address=ADDRESS_1, channel=80, data_rate=CrazyradioDataRate.DR_2MPS
)
CONFIG_2 = RadioConfiguration(
    address=ADDRESS_2, channel=60, data_rate=CrazyradioDataRate.DR_1MPS
)

#: Control requests that the driver sends at open time
RESET_SEQUENCE = [
    ("ctrl", Request.SET_DATA_RATE, 2, 0, b""),
    ("ctrl", Request.SET_RADIO_CHANNEL, 2, 0, b""),
    ("ctrl", Request.SET_CONT_CARRIER, 0, 0, b""),
    ("ctrl", Request.SET_RADIO_ADDRESS, 0, 0, b"\xe7" * 5),
    ("ctrl", Request.SET_RADIO_POWER, 3, 0, b""),
    ("ctrl", Request.SET_RADIO_ARC, 3, 0, b""),
    ("ctrl", Request.SET_RADIO_ARD, 0x80 | 32, 0, b""),
    ("ctrl", Request.ACK_ENABLE, 1, 0, b""),
]


def test_reset_sequence():
    device = FakeUSBDevice()
    open_radio(device)

    assert device.log == RESET_SEQUENCE


def test_switching_addresses_uses_control_transfers():
    device = FakeUSBDevice()
    radio = open_radio(device)
    device.clear_log()

    device.replies.extend([b"\x01", b"\x01", b"\x01"])
    radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")
    radio._configure_send_and_receive_bytes(CONFIG_2, b"\xff")
    radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")

    assert device.log == [
        ("ctrl", Request.SET_RADIO_CHANNEL, 80, 0, b""),
        ("ctrl", Request.SET_RADIO_ADDRESS, 0, 0, ADDRESS_1),
        ("write", b"\xff"),
        ("read",),
        ("ctrl", Request.SET_DATA_RATE, 1, 0, b""),
        ("ctrl", Request.SET_RADIO_CHANNEL, 60, 0, b""),
        ("ctrl", Request.SET_RADIO_ADDRESS, 0, 0, ADDRESS_2),
        ("write", b"\xff"),
        ("read",),
        ("ctrl", Request.SET_DATA_RATE, 2, 0, b""),
        ("ctrl", Request.SET_RADIO_CHANNEL, 80, 0, b""),
        ("ctrl", Request.SET_RADIO_ADDRESS, 0, 0, ADDRESS_1),
        ("write", b"\xff"),
        ("read",),
    ]


def test_reply_parsing():
    device = FakeUSBDevice()
    radio = open_radio(device)

    device.replies.append(b"\x23\xaa\xbb")
    ack = radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")
    assert ack is not None
    assert ack.ack and ack.power_detector_status
    assert ack.retry_count == 2
    assert ack.data == b"\xaa\xbb"

    device.replies.append(b"\x00")
    ack = radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")
    assert ack is not None
    assert not ack.ack
    assert ack.retry_count == 3


def test_usb_timeout_returns_none():
    device = FakeUSBDevice()
    radio = open_radio(device)

    assert radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff") is None


def test_packet_without_ack_reads_nothing():
    device = FakeUSBDevice()
    radio = open_radio(device)
    radio._set_ack_enable(False)
    device.clear_log()

    config = RadioConfiguration(address=BROADCAST_ADDRESS, channel=80)
    ack = radio._configure_send_and_receive_bytes(config, b"\x3c\x00")

    # The radio sends no reply to packets without acks; waiting for one would
    # block until the USB timeout
    assert ack is None
    assert device.reads == 0
    assert device.writes == [b"\x3c\x00"]


def test_packet_with_ack_enabled_again_reads_reply():
    device = FakeUSBDevice()
    radio = open_radio(device)
    radio._set_ack_enable(False)
    radio._set_ack_enable(True)
    device.clear_log()

    device.replies.append(b"\x01")
    ack = radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")

    assert ack is not None and ack.ack
    assert device.reads == 1


def test_firmware_scan():
    device = FakeUSBDevice()
    radio = open_radio(device)
    device.scan_result = b"\x50"
    device.clear_log()

    result = radio._scan([RadioConfiguration()], address=ADDRESS_1)

    assert result == [
        RadioConfiguration(
            address=ADDRESS_1, channel=80, data_rate=CrazyradioDataRate.DR_2MPS
        )
    ]
    assert device.log == [
        ("ctrl", Request.SET_RADIO_ADDRESS, 0, 0, ADDRESS_1),
        ("ctrl", Request.SCAN_CHANNELS, 0, 125, b"\xff\xff\xff"),
        ("ctrl_in", Request.SCAN_CHANNELS, 0, 0),
    ]


def test_channel_is_set_again_after_firmware_scan():
    device = FakeUSBDevice()
    radio = open_radio(device)

    device.replies.append(b"\x01")
    radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")
    radio._scan([RadioConfiguration()], address=ADDRESS_1)

    # The firmware scan left the radio on an unknown channel. The driver must
    # set the channel again before the next packet, even for the same
    # configuration object.
    device.clear_log()
    device.replies.append(b"\x01")
    radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")

    assert device.log == [
        ("ctrl", Request.SET_RADIO_CHANNEL, 80, 0, b""),
        ("write", b"\xff"),
        ("read",),
    ]
