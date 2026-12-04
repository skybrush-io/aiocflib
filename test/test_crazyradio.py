"""Tests for the low-level Crazyradio driver, using a fake USB device."""

from array import array
from collections import deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace

from pytest import fixture, mark, raises

from aiocflib.drivers import crazyradio as cr
from aiocflib.drivers.crazyradio import (
    Acknowledgment,
    Crazyradio,
    CrazyradioConfigurationRequest,
    CrazyradioInlineMode,
    RadioConfiguration,
)
from aiocflib.utils.addressing import CrazyradioDataRate
from aiocflib.utils.usb import USBError

pytestmark = mark.anyio

Request = CrazyradioConfigurationRequest

ADDRESS_1 = b"\xe7\xe7\xe7\xe7\x01"
ADDRESS_2 = b"\xe7\xe7\xe7\xe7\x02"
BROADCAST_ADDRESS = b"\xff\xe7\xe7\xe7\xe7"

#: Firmware version of a Crazyradio 2.0 that supports inline mode
CR2 = 0x0504


@fixture
def anyio_backend():
    return "trio"


@fixture(autouse=True)
def use_pyusb1(monkeypatch):
    monkeypatch.setattr(cr, "is_pyusb1", True)
    monkeypatch.delenv(cr.INLINE_MODE_ENV_VAR, raising=False)


class FakeUSBDevice:
    """Fake pyusb device that records control transfers and bulk writes, and
    returns scripted replies on the bulk IN endpoint.
    """

    def __init__(
        self,
        bcd: int = 0x0099,
        *,
        inline_modes: tuple[int, ...] = (0, 1, 2),
    ):
        """Constructor.

        Parameters:
            bcd: the BCD-encoded firmware version of the device
            inline_modes: the inline modes that the firmware accepts. The
                firmware stalls SET_INLINE_MODE requests with other modes.
        """
        self.bcdDevice = bcd
        self.bus = 1
        self.address = id(self) & 0xFF
        self.inline_modes = inline_modes

        self.log: list[tuple] = []
        self.replies: deque[bytes] = deque()
        self.responder: Callable[[bytes], bytes | None] | None = None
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

        if bRequest == Request.SET_INLINE_MODE and wValue not in self.inline_modes:
            raise USBError("Pipe error")

        self.log.append(
            ("ctrl", bRequest, wValue, wIndex, bytes(data_or_wLength or b""))
        )

    def write(self, endpoint, data, timeout=None) -> None:
        data = bytes(data)
        self.log.append(("write", data))
        if self.responder is not None:
            reply = self.responder(data)
            if reply is not None:
                self.replies.append(reply)

    def read(self, endpoint, size, timeout=None):
        self.log.append(("read",))
        if not self.replies:
            raise USBError("Operation timed out")
        return array("B", self.replies.popleft())

    @property
    def control_requests(self) -> list[int]:
        return [entry[1] for entry in self.log if entry[0] == "ctrl"]

    @property
    def writes(self) -> list[bytes]:
        return [entry[1] for entry in self.log if entry[0] == "write"]

    @property
    def reads(self) -> int:
        return sum(1 for entry in self.log if entry[0] == "read")

    def clear_log(self) -> None:
        self.log.clear()


def open_radio(device: FakeUSBDevice, **kwds) -> Crazyradio:
    """Creates a Crazyradio for the fake device and runs its setup function
    synchronously, without a worker thread.
    """
    radio = Crazyradio(device, **kwds)
    radio._configure_device()
    return radio


def inline_header(
    data_rate: int, channel: int, address: bytes, payload: bytes, *, ack: bool = True
) -> bytes:
    return (
        bytes((8 + len(payload), data_rate | (0x10 if ack else 0), channel))
        + address
        + payload
    )


CONFIG_1 = RadioConfiguration(
    address=ADDRESS_1, channel=80, data_rate=CrazyradioDataRate.DR_2MPS
)
CONFIG_2 = RadioConfiguration(
    address=ADDRESS_2, channel=60, data_rate=CrazyradioDataRate.DR_1MPS
)
CONFIG_3 = RadioConfiguration(
    address=ADDRESS_2, channel=60, data_rate=CrazyradioDataRate.DR_2MPS
)

#: Control requests that the driver sends at open time, before inline mode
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


# Legacy mode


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


# Detection


def test_old_firmware_does_not_use_inline_mode():
    device = FakeUSBDevice(bcd=0x0099)
    radio = open_radio(device)

    assert radio.inline_mode is CrazyradioInlineMode.OFF
    assert device.log == RESET_SEQUENCE


def test_crazyradio_2_before_5_1_does_not_use_inline_mode():
    device = FakeUSBDevice(bcd=0x0500)
    radio = open_radio(device)

    assert radio.inline_mode is CrazyradioInlineMode.OFF
    assert Request.SET_INLINE_MODE not in device.control_requests


def test_stalled_inline_mode_request_means_no_inline_mode():
    device = FakeUSBDevice(bcd=0x0501, inline_modes=(0,))
    radio = open_radio(device)

    assert radio.inline_mode is CrazyradioInlineMode.OFF
    assert device.log == RESET_SEQUENCE


def test_inline_mode_with_rssi_preferred():
    device = FakeUSBDevice(bcd=0x0504)
    radio = open_radio(device)

    assert radio.inline_mode is CrazyradioInlineMode.ON_WITH_RSSI
    assert device.log == [*RESET_SEQUENCE, ("ctrl", Request.SET_INLINE_MODE, 2, 0, b"")]


def test_falls_back_to_inline_mode_without_rssi():
    device = FakeUSBDevice(bcd=0x0501, inline_modes=(0, 1))
    radio = open_radio(device)

    assert radio.inline_mode is CrazyradioInlineMode.ON
    assert device.log[-1] == ("ctrl", Request.SET_INLINE_MODE, 1, 0, b"")


def test_two_digit_minor_version_is_detected():
    # 5.10 must not be confused with 5.1 < 5.4
    device = FakeUSBDevice(bcd=0x0510)
    radio = open_radio(device)

    assert radio._version_tuple == (5, 10)
    assert radio.inline_mode is CrazyradioInlineMode.ON_WITH_RSSI


def test_inline_mode_opt_out_with_argument():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device, inline_mode=False)

    assert radio.inline_mode is CrazyradioInlineMode.OFF
    assert device.log == RESET_SEQUENCE


@mark.parametrize("value", ["0", "false", "No", "off"])
def test_inline_mode_opt_out_with_environment_variable(monkeypatch, value):
    monkeypatch.setenv(cr.INLINE_MODE_ENV_VAR, value)
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)

    assert radio.inline_mode is CrazyradioInlineMode.OFF


def test_argument_overrides_environment_variable(monkeypatch):
    monkeypatch.setenv(cr.INLINE_MODE_ENV_VAR, "0")
    device = FakeUSBDevice(CR2)
    radio = open_radio(device, inline_mode=True)

    assert radio.inline_mode is CrazyradioInlineMode.ON_WITH_RSSI


# Header encoding and reply parsing


def test_inline_header_encoding():
    device = FakeUSBDevice(CR2, inline_modes=(0, 1))
    radio = open_radio(device)
    device.clear_log()

    device.replies.append(b"\x02\x01")
    radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")
    device.replies.append(b"\x02\x01")
    radio._configure_send_and_receive_bytes(CONFIG_3, b"\x10\x20\x30")
    device.replies.append(b"\x02\x04")
    radio._configure_send_and_receive_bytes(
        CONFIG_1.replace(data_rate=CrazyradioDataRate.DR_250KPS), b"\xff"
    )

    assert device.writes == [
        bytes((9, 0x12, 80)) + ADDRESS_1 + b"\xff",
        bytes((11, 0x12, 60)) + ADDRESS_2 + b"\x10\x20\x30",
        bytes((9, 0x10, 80)) + ADDRESS_1 + b"\xff",
    ]


def test_inline_header_without_ack():
    device = FakeUSBDevice(CR2, inline_modes=(0, 1))
    radio = open_radio(device)
    radio._set_ack_enable(False)
    device.clear_log()

    device.replies.append(b"\x02\x00")
    radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")

    assert device.writes == [bytes((9, 0x02, 80)) + ADDRESS_1 + b"\xff"]
    assert device.control_requests == []


def test_inline_reply_with_ack_and_payload():
    device = FakeUSBDevice(CR2, inline_modes=(0, 1))
    radio = open_radio(device)

    device.replies.append(b"\x05\x23\xaa\xbb\xcc")
    ack = radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")

    assert ack is not None
    assert ack.ack
    assert ack.power_detector_status
    assert ack.retry_count == 2
    assert ack.data == b"\xaa\xbb\xcc"
    assert ack.rssi is None
    assert not ack.invalid_settings


def test_inline_reply_ignores_bytes_beyond_length():
    device = FakeUSBDevice(CR2, inline_modes=(0, 1))
    radio = open_radio(device)

    device.replies.append(b"\x03\x01\xaa\xbb\xcc")
    ack = radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")

    assert ack is not None
    assert ack.data == b"\xaa"


def test_inline_reply_without_ack():
    device = FakeUSBDevice(CR2, inline_modes=(0, 1))
    radio = open_radio(device)

    device.replies.append(b"\x02\x30")
    ack = radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")

    assert ack is not None
    assert not ack.ack
    assert ack.retry_count == 3
    assert ack.data == b""


def test_inline_reply_with_invalid_settings():
    device = FakeUSBDevice(CR2, inline_modes=(0, 1))
    radio = open_radio(device)

    config = RadioConfiguration(
        address=ADDRESS_1, channel=110, data_rate=CrazyradioDataRate.DR_2MPS
    )
    device.replies.append(b"\x02\x04")
    ack = radio._configure_send_and_receive_bytes(config, b"\xff")

    # Same as the "no ack" reply that the radio gives outside inline mode
    assert ack is not None
    assert ack.invalid_settings
    assert not ack.ack
    assert ack.retry_count == 3


def test_inline_reply_with_rssi():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)
    assert radio.inline_mode is CrazyradioInlineMode.ON_WITH_RSSI

    device.replies.append(b"\x05\x11\x3c\xaa\xbb")
    ack = radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")

    assert ack is not None
    assert ack.ack
    assert ack.retry_count == 1
    assert ack.rssi == -60
    assert ack.data == b"\xaa\xbb"


def test_inline_reply_with_rssi_without_ack():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)

    device.replies.append(b"\x03\x30\x00")
    ack = radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")

    assert ack is not None
    assert not ack.ack
    assert ack.rssi is None
    assert ack.data == b""


def test_malformed_inline_reply():
    assert Acknowledgment.from_inline_array(array("B", b"\x02"), arc=3) is None
    assert Acknowledgment.from_inline_array(array("B", b"\x01\x01"), arc=3) is None
    assert (
        Acknowledgment.from_inline_array(array("B", b"\x02\x01"), arc=3, with_rssi=True)
        is None
    )


def test_inline_usb_timeout_returns_none():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)

    assert radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff") is None


# Switching between devices


def test_no_control_transfers_when_switching_addresses_in_inline_mode():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)
    device.clear_log()

    for _ in range(5):
        for config in (CONFIG_1, CONFIG_3):
            device.replies.append(b"\x03\x01\x00")
            ack = radio._configure_send_and_receive_bytes(config, b"\xff")
            assert ack is not None and ack.ack

    assert device.control_requests == []
    assert len(device.writes) == 10
    assert device.reads == 10


def test_configure_context_then_send_in_inline_mode():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)
    device.clear_log()

    radio._configure(CONFIG_3)
    device.replies.append(b"\x03\x01\x00")
    radio._send_and_receive_bytes(b"\xf3")

    assert device.control_requests == []
    assert device.writes == [inline_header(2, 60, ADDRESS_2, b"\xf3")]


# Broadcasts without acks


def test_broadcast_without_ack_in_inline_mode_reads_one_reply():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)
    radio._set_ack_enable(False)
    device.clear_log()

    config = RadioConfiguration(address=BROADCAST_ADDRESS, channel=80)
    device.replies.append(b"\x03\x00\x00")
    ack = radio._configure_send_and_receive_bytes(config, b"\x3c\x00")

    assert ack is not None
    assert not ack.ack
    assert device.reads == 1
    assert not device.replies
    assert device.control_requests == []
    assert device.writes == [
        inline_header(2, 80, BROADCAST_ADDRESS, b"\x3c\x00", ack=False)
    ]


# Scans


def make_responder(
    radio: Crazyradio, reachable: set[tuple[int, int, bytes]]
) -> Callable[[bytes], bytes | None]:
    """Creates a function that simulates the replies of the dongle in inline
    mode, with devices listening on the given (data rate, channel, address)
    triplets.
    """

    def respond(packet: bytes) -> bytes | None:
        data_rate, channel, address = packet[1] & 0x03, packet[2], packet[3:8]
        with_rssi = radio.inline_mode is CrazyradioInlineMode.ON_WITH_RSSI
        rssi = b"\x28" if with_rssi else b""
        if data_rate == 0 or channel > 100:
            return bytes((2 + len(rssi), 0x04)) + rssi
        elif (data_rate, channel, address) in reachable:
            return bytes((2 + len(rssi), 0x01)) + rssi
        else:
            return bytes((2 + len(rssi), 0x30)) + rssi

    return respond


def test_scan_in_inline_mode_keeps_inline_mode():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)
    device.responder = make_responder(radio, {(2, 80, ADDRESS_1), (2, 80, ADDRESS_2)})
    device.clear_log()

    targets = [
        RadioConfiguration(data_rate=CrazyradioDataRate.DR_2MPS),
        RadioConfiguration(data_rate=CrazyradioDataRate.DR_250KPS),
    ]
    result = radio._scan(targets, address=[ADDRESS_1, ADDRESS_2])

    assert sorted(result) == sorted(
        [
            RadioConfiguration(
                address=ADDRESS_1, channel=80, data_rate=CrazyradioDataRate.DR_2MPS
            ),
            RadioConfiguration(
                address=ADDRESS_2, channel=80, data_rate=CrazyradioDataRate.DR_2MPS
            ),
        ]
    )

    # The scan made no control transfers. Each packet carried its own
    # settings, and every write got exactly one reply.
    assert device.control_requests == []
    assert device.reads == len(device.writes)
    assert not device.replies
    assert radio._inline_mode_active_in_firmware

    # Regular traffic after the scan still uses inline mode
    device.clear_log()
    radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")
    assert device.control_requests == []
    assert device.writes == [inline_header(2, 80, ADDRESS_1, b"\xff")]


def test_scan_restores_settings_of_next_configured_packet():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)
    device.responder = make_responder(radio, set())

    device.replies.append(b"\x03\x01\x00")
    radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")
    radio._scan([RadioConfiguration(channel=10)], address=ADDRESS_2)

    # The same configuration object again. The scan changed the settings in
    # the meanwhile, and the next packet must use CONFIG_1 again.
    device.clear_log()
    radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")
    assert device.writes == [inline_header(2, 80, ADDRESS_1, b"\xff")]


# Inline mode turned off by a control request


def test_inline_mode_is_turned_on_again_after_disabling_request():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)
    device.clear_log()

    # Simulate a control request that turns off inline mode in the firmware
    radio._send_control_request(Request.SET_RADIO_CHANNEL, 10)
    assert not radio._inline_mode_active_in_firmware

    device.replies.append(b"\x03\x01\x00")
    radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")

    assert device.log[1] == ("ctrl", Request.SET_INLINE_MODE, 2, 0, b"")
    assert device.log[2] == ("write", inline_header(2, 80, ADDRESS_1, b"\xff"))
    assert radio._inline_mode_active_in_firmware


def test_other_control_requests_keep_inline_mode():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)
    device.clear_log()

    radio._set_arc(5)
    radio._set_power(cr.CrazyradioPower.P_M6DBM)
    radio._set_ack_enable(False)
    radio._set_ack_enable(True)

    device.replies.append(b"\x03\x01\x00")
    radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")

    assert device.control_requests == [Request.SET_RADIO_ARC, Request.SET_RADIO_POWER]
    assert radio._arc == 5


def test_send_before_configuration_in_inline_mode_uses_reset_settings():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)
    device.clear_log()

    device.replies.append(b"\x03\x01\x00")
    radio._send_and_receive_bytes(b"\xff")

    assert device.writes == [inline_header(2, 2, b"\xe7" * 5, b"\xff")]


def test_teardown_turns_inline_mode_off(monkeypatch):
    monkeypatch.setattr(cr, "release_device", lambda device: None)
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)
    device.clear_log()

    radio._teardown_device(None, None, None)

    assert device.log == [("ctrl", Request.SET_INLINE_MODE, 0, 0, b"")]
    assert radio.inline_mode is CrazyradioInlineMode.OFF


def test_invalid_channel_rejected_before_sending():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)

    with raises(ValueError):
        radio._set_channel(126)


# Asynchronous API, through the worker thread


@asynccontextmanager
async def fake_claim_device(device):
    yield


async def test_async_api_in_inline_mode(monkeypatch):
    monkeypatch.setattr(cr, "release_device", lambda device: None)
    monkeypatch.setattr(cr, "claim_device", fake_claim_device)

    device = FakeUSBDevice(CR2)
    async with Crazyradio(device) as radio:
        device.responder = make_responder(
            radio._radio, {(2, 80, ADDRESS_1), (2, 60, ADDRESS_2)}
        )
        device.clear_log()

        ack = await radio.configure_send_and_receive_bytes(CONFIG_1, b"\xff")
        assert ack is not None and ack.ack

        async with radio.configure(CONFIG_3):
            ack = await radio.send_and_receive_bytes(b"\xff")
            assert ack is not None and ack.ack

        result = await radio.scan(
            [RadioConfiguration(data_rate=CrazyradioDataRate.DR_2MPS)],
            address=ADDRESS_1,
        )
        assert [target.channel for target in result] == [80]

        assert device.control_requests == []


# Acknowledgments requested per packet


def test_packet_without_ack_in_inline_mode_needs_no_control_transfers():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)
    device.clear_log()

    config = RadioConfiguration(address=BROADCAST_ADDRESS, channel=80)
    device.replies.append(b"\x03\x00\x00")
    ack = radio._configure_send_and_receive_bytes(config, b"\x3c\x00", ack=False)

    assert ack is not None and not ack.ack
    assert device.log == [
        ("write", inline_header(2, 80, BROADCAST_ADDRESS, b"\x3c\x00", ack=False)),
        ("read",),
    ]

    # The next packet uses the setting of the radio again
    device.clear_log()
    device.replies.append(b"\x03\x01\x00")
    radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")
    assert device.writes == [inline_header(2, 80, ADDRESS_1, b"\xff", ack=True)]


def test_packet_with_ack_in_inline_mode_when_acks_are_disabled():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)
    radio._set_ack_enable(False)
    device.clear_log()

    device.replies.append(b"\x03\x01\x00")
    radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff", ack=True)

    assert device.writes == [inline_header(2, 80, ADDRESS_1, b"\xff", ack=True)]


def test_packet_without_ack_in_legacy_mode_toggles_ack_setting():
    device = FakeUSBDevice()
    radio = open_radio(device)
    config = RadioConfiguration(address=BROADCAST_ADDRESS, channel=80)
    device.replies.append(b"\x01")
    radio._configure_send_and_receive_bytes(config, b"\xff")
    device.clear_log()

    ack = radio._configure_send_and_receive_bytes(config, b"\x3c\x00", ack=False)

    assert ack is None
    assert device.log == [
        ("ctrl", Request.ACK_ENABLE, 0, 0, b""),
        ("write", b"\x3c\x00"),
        ("ctrl", Request.ACK_ENABLE, 1, 0, b""),
    ]
    assert radio._ack_enabled


def test_packet_with_ack_matching_the_radio_setting_in_legacy_mode():
    device = FakeUSBDevice()
    radio = open_radio(device)
    radio._configure(CONFIG_1)
    device.clear_log()

    device.replies.append(b"\x01")
    radio._send_and_receive_bytes(b"\xff", ack=True)

    assert device.log == [("write", b"\xff"), ("read",)]


# Workaround for 1M packets in inline mode


def test_1m_packet_in_inline_mode_uses_control_requests():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)
    device.clear_log()

    device.replies.append(b"\x31\xaa")
    ack = radio._configure_send_and_receive_bytes(CONFIG_2, b"\xff")

    # Firmware 5.4 sends 1M inline packets at 2M; the driver must use control
    # requests and a legacy packet instead
    assert ack is not None
    assert ack.ack and ack.retry_count == 3 and ack.data == b"\xaa"
    assert device.log == [
        ("ctrl", Request.SET_DATA_RATE, 1, 0, b""),
        ("ctrl", Request.SET_RADIO_CHANNEL, 60, 0, b""),
        ("ctrl", Request.SET_RADIO_ADDRESS, 0, 0, ADDRESS_2),
        ("ctrl", Request.ACK_ENABLE, 1, 0, b""),
        ("write", b"\xff"),
        ("read",),
    ]
    assert not radio._inline_mode_active_in_firmware

    # The next 2M packet sets the data rate of the radio back to 2M before it
    # turns inline mode on again
    device.clear_log()
    device.replies.append(b"\x03\x01\x00")
    radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")

    assert device.log == [
        ("ctrl", Request.SET_DATA_RATE, 2, 0, b""),
        ("ctrl", Request.SET_INLINE_MODE, 2, 0, b""),
        ("write", inline_header(2, 80, ADDRESS_1, b"\xff")),
        ("read",),
    ]

    # Later 2M packets need no control requests
    device.clear_log()
    device.replies.append(b"\x03\x01\x00")
    radio._configure_send_and_receive_bytes(CONFIG_3, b"\xff")
    assert device.control_requests == []


def test_1m_packet_without_ack_in_inline_mode_reads_nothing():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)
    device.clear_log()

    ack = radio._configure_send_and_receive_bytes(CONFIG_2, b"\xff", ack=False)

    assert ack is None
    assert device.reads == 0
    assert ("ctrl", Request.ACK_ENABLE, 0, 0, b"") in device.log

    # The ack setting of the radio is unchanged; the next inline packet
    # requests an acknowledgment
    device.clear_log()
    device.replies.append(b"\x03\x01\x00")
    radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")
    assert device.writes == [inline_header(2, 80, ADDRESS_1, b"\xff", ack=True)]


def test_1m_scan_in_inline_mode_uses_firmware_scan():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)
    device.scan_result = b"\x03"
    device.clear_log()

    result = radio._scan(
        [RadioConfiguration(data_rate=CrazyradioDataRate.DR_1MPS)], address=ADDRESS_2
    )

    assert result == [
        RadioConfiguration(
            address=ADDRESS_2, channel=3, data_rate=CrazyradioDataRate.DR_1MPS
        )
    ]

    # The firmware scan uses the settings of the dongle; the driver sends them
    # with control requests first
    assert device.log == [
        ("ctrl", Request.SET_DATA_RATE, 1, 0, b""),
        ("ctrl", Request.SET_RADIO_CHANNEL, 2, 0, b""),
        ("ctrl", Request.SET_RADIO_ADDRESS, 0, 0, ADDRESS_2),
        ("ctrl", Request.ACK_ENABLE, 1, 0, b""),
        ("ctrl", Request.SCAN_CHANNELS, 0, 125, b"\xff\xff\xff"),
        ("ctrl_in", Request.SCAN_CHANNELS, 0, 0),
    ]

    # 2M traffic after the scan uses inline mode again, on 2M
    device.clear_log()
    device.replies.append(b"\x03\x01\x00")
    radio._configure_send_and_receive_bytes(CONFIG_1, b"\xff")
    assert device.log == [
        ("ctrl", Request.SET_DATA_RATE, 2, 0, b""),
        ("ctrl", Request.SET_INLINE_MODE, 2, 0, b""),
        ("write", inline_header(2, 80, ADDRESS_1, b"\xff")),
        ("read",),
    ]


def test_2m_scan_in_inline_mode_does_not_use_firmware_scan():
    device = FakeUSBDevice(CR2)
    radio = open_radio(device)
    device.responder = make_responder(radio, {(2, 7, ADDRESS_2)})
    device.clear_log()

    result = radio._scan(
        [RadioConfiguration(data_rate=CrazyradioDataRate.DR_2MPS)], address=ADDRESS_2
    )

    assert [target.channel for target in result] == [7]
    assert device.control_requests == []
    assert device.reads == 126


async def test_communicator_reports_inline_mode(monkeypatch):
    monkeypatch.setattr(cr, "release_device", lambda device: None)
    monkeypatch.setattr(cr, "claim_device", fake_claim_device)

    async with Crazyradio(FakeUSBDevice(CR2)) as radio:
        assert radio.inline_mode is CrazyradioInlineMode.ON_WITH_RSSI

    async with Crazyradio(FakeUSBDevice()) as radio:
        assert radio.inline_mode is CrazyradioInlineMode.OFF
