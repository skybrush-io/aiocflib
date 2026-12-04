"""Asynchronous USB driver for the Crazyradio USB dongle."""

from __future__ import annotations

from array import array
from binascii import hexlify
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from enum import IntEnum
from functools import total_ordering, wraps
from os import environ
from sys import exc_info
from types import TracebackType
from typing import TypeAlias

from anyio import Lock, to_thread

from aiocflib.errors import NotFoundError
from aiocflib.utils.addressing import (
    DEFAULT_RADIO_ADDRESS as DEFAULT_ADDRESS,
)
from aiocflib.utils.addressing import (
    CrazyradioAddress,
    CrazyradioAddressLike,
    CrazyradioDataRate,
    parse_radio_uri,
    to_radio_address,
)
from aiocflib.utils.concurrency import Full, ThreadContext
from aiocflib.utils.usb import (
    USBDevice,
    USBError,
    claim_device,
    find_devices,
    get_vendor_setup,
    is_pyusb1,
    release_device,
    send_vendor_setup,
)

__author__ = "CollMot Robotics Ltd"
__all__ = ("Crazyradio", "DEFAULT_ADDRESS")


CRADIO_VID = 0x1915
CRADIO_PID = 0x7777


class CrazyradioConfigurationRequest(IntEnum):
    """Enum representing the configuration requests supported by the radio.

    See http://wiki.bitcraze.se/projects:crazyradio:protocol for documentation
    """

    SET_RADIO_CHANNEL = 0x01
    SET_RADIO_ADDRESS = 0x02
    SET_DATA_RATE = 0x03
    SET_RADIO_POWER = 0x04
    SET_RADIO_ARD = 0x05
    SET_RADIO_ARC = 0x06
    ACK_ENABLE = 0x10
    SET_CONT_CARRIER = 0x20
    SCAN_CHANNELS = 0x21
    SET_INLINE_MODE = 0x23
    LAUNCH_BOOTLOADER = 0xFF


class CrazyradioInlineMode(IntEnum):
    """Enum representing the inline modes of the Crazyradio 2.0 (firmware 5.1
    or later).

    In inline mode, the data rate, channel, address and the ack flag travel in
    a header in front of each packet on the bulk OUT endpoint. The host does not
    need control transfers to switch between devices.
    """

    OFF = 0
    ON = 1
    ON_WITH_RSSI = 2


#: Requests that turn inline mode off in the Crazyradio 2.0 firmware
_REQUESTS_DISABLING_INLINE_MODE = frozenset(
    (
        CrazyradioConfigurationRequest.SET_RADIO_CHANNEL,
        CrazyradioConfigurationRequest.SET_RADIO_ADDRESS,
        CrazyradioConfigurationRequest.SET_DATA_RATE,
        CrazyradioConfigurationRequest.ACK_ENABLE,
    )
)

#: Length of the header in front of each packet on the bulk OUT endpoint in
#: inline mode
INLINE_OUT_HEADER_LENGTH = 8

#: Data rates that the dongle cannot send correctly in inline mode. Firmware 5.4
#: passes the data rate of the inline header to its radio driver without
#: converting it to the enum of the radio driver. Packets with 1M in the header
#: go out at 2M. Packets with 2M in the header keep the data rate that the radio
#: used before.
_DATA_RATES_BROKEN_IN_INLINE_MODE = frozenset((CrazyradioDataRate.DR_1MPS,))

#: Minimum firmware version (major, minor) that supports inline mode
INLINE_MODE_MIN_VERSION = (5, 1)

#: Name of the environment variable that can turn inline mode off. Inline mode
#: is off if the variable is set to 0, false, no or off.
INLINE_MODE_ENV_VAR = "AIOCFLIB_CRAZYRADIO_INLINE_MODE"


class CrazyradioPower(IntEnum):
    """Enum representing the power levels supported by the radio."""

    P_M18DBM = 0
    P_M12DBM = 1
    P_M6DBM = 2
    P_0DBM = 3


def _find_devices(serial: str | None = None) -> list[USBDevice]:
    """Returns a list of Crazyradio dongles currently connected to the computer.

    This function uses `pyusb` functions directly, hence it will block the
    calling thread. You must call it in a separate worker thread when you use
    it in conjunction with an asyncio framework.

    Parameters:
        serial: when specified, returns only those devices that match the given
            serial number. (Typically there will be only a single device).

    Returns:
        the list of Crazyradio dongles
    """
    candidates = find_devices(vid=CRADIO_VID, pid=CRADIO_PID)
    if serial is not None:
        candidates = [dev for dev in candidates if dev.serial_number == serial]
    return candidates


def _inline_mode_allowed_by_environment() -> bool:
    """Returns whether the environment allows the usage of inline mode."""
    value = environ.get(INLINE_MODE_ENV_VAR, "").strip().lower()
    return value not in ("0", "false", "no", "off")


def _parse_bcd_version(bcd: int) -> tuple[int, int]:
    """Parses a BCD-encoded USB device version number into a (major, minor)
    integer tuple. ``0x0504`` becomes ``(5, 4)`` and ``0x0510`` becomes
    ``(5, 10)``.
    """
    major, minor = bcd >> 8, bcd & 0xFF
    try:
        return int(f"{major:x}"), int(f"{minor:x}")
    except ValueError:
        # Not a valid BCD number; use the raw bytes instead
        return major, minor


def get_serials() -> tuple[str]:
    """Returns the serial numbers of all the connected Crazyradio dongles.

    Returns:
        the serial numbers of all the connected Crazyradio dongles
    """
    return tuple(dev.serial_number for dev in _find_devices())


class Acknowledgment:
    """Simple value object representing an acknowledgment from the radio."""

    @classmethod
    def from_array(cls, data: array, arc: int):
        """Constructs an acknowledgment from the raw bytes received from the
        radio via the USB connection when the radio is not in inline mode.

        Parameters:
            data: the byte array that was received
            arc: the value of the ACK retry count in the connection; used when
                the input indicates that the packet was not acknowledged
        """
        result = cls()
        if data[0] != 0:
            result.ack = bool(data[0] & 0x01)
            result.power_detector_status = bool(data[0] & 0x02)
            result.retry_count = data[0] >> 4
            result.data = bytes(data[1:])
        else:
            result.retry_count = arc
        return result

    @classmethod
    def from_inline_array(
        cls, data: array, arc: int, *, with_rssi: bool = False
    ) -> Acknowledgment | None:
        """Constructs an acknowledgment from the raw bytes received from the
        radio via the USB connection when the radio is in inline mode.

        Parameters:
            data: the byte array that was received
            arc: the value of the ACK retry count in the connection; used when
                the radio reports invalid settings, to match the reply that the
                radio would give outside inline mode
            with_rssi: whether the reply contains the RSSI of the
                acknowledgment (inline mode 2)

        Returns:
            the parsed acknowledgment, or `None` if the reply is malformed
        """
        header_length = 3 if with_rssi else 2
        if len(data) < header_length:
            return None

        length = min(data[0], len(data))
        if length < header_length:
            return None

        status = data[1]
        result = cls(
            bytes(data[header_length:length]),
            ack=bool(status & 0x01),
            power_detector_status=bool(status & 0x02),
            retry_count=status >> 4,
            invalid_settings=bool(status & 0x04),
        )
        if result.invalid_settings:
            # The packet was not sent. Outside inline mode, the radio sends a
            # zero status byte in this case, which means a full set of retries.
            result.retry_count = arc
        elif with_rssi and result.ack:
            result.rssi = -data[2]
        return result

    def __init__(
        self,
        data: bytes = b"",
        *,
        ack: bool = False,
        power_detector_status: bool = False,
        retry_count: int = 0,
        rssi: int | None = None,
        invalid_settings: bool = False,
    ):
        """Constructor.

        Parameters:
            data: the payload of the acknowledgment
            ack: whether the packet was acknowledged
            power_detector_status: whether the received power was above
                -64 dBm
            retry_count: number of retries before the packet was acknowledged
            rssi: the received signal strength of the acknowledgment in dBm,
                if known. Only Crazyradio 2.0 dongles in inline mode report it.
            invalid_settings: whether the radio refused to send the packet
                because the data rate or the channel is not supported. Only
                Crazyradio 2.0 dongles in inline mode report it.
        """
        self.ack = ack
        self.power_detector_status = power_detector_status
        self.retry_count = retry_count
        self.data = data
        self.rssi = rssi
        self.invalid_settings = invalid_settings

    def __repr__(self) -> str:
        return (
            "{0.__class__.__name__}({0.data!r}, ack={0.ack!r}, "
            "power_detector_status={0.power_detector_status!r}, "
            "retry_count={0.retry_count!r}, rssi={0.rssi!r}, "
            "invalid_settings={0.invalid_settings!r})"
        ).format(self)


@total_ordering
class RadioConfiguration:
    """Simple value class that contains the commonly used configuration variables
    of a Crazyradio instance that we expect the user to provide when sending
    packets.

    This class is also used to specify a single configuration of a radio scan
    for reachable devices.
    """

    @classmethod
    def ensure(cls, value: RadioConfigurationLike) -> RadioConfiguration:
        """When the input is a string, converts it into a RadioConfiguration_
        object, assuming that it contains a ``radio://`` URI. When the input
        is a RadioConfiguration_, it returns the object intact.

        Raises:
            TypeError: if the input is neither a string nor a RadioConfiguration
        """
        if isinstance(value, str):
            return cls.from_uri(value)
        elif isinstance(value, cls):
            return value
        else:
            raise TypeError("expected string or {0}, got {1!r}", cls.__name__, value)

    @classmethod
    def from_uri(cls, uri: str) -> RadioConfiguration:
        """Creates a RadioConfiguration_ object from a ``radio://`` URI.

        The scheme of the supplied URI is ignored; it is assumed that the rest
        of the URI follows the format used for ``radio://`` URIs, and that the
        first path component is the radio index (which will also be ignored).
        """
        parts = parse_radio_uri(uri)
        del parts["index"]
        return cls(**parts)

    def __init__(
        self,
        *,
        address: CrazyradioAddressLike | None = None,
        channel: int | None = None,
        data_rate: CrazyradioDataRate = CrazyradioDataRate.DR_2MPS,
        scheme: str = "radio",
    ):
        """Constructor.

        Parameters:
            address: the address to use for sending packets
            data_rate: the data rate to use for sending packets
            channel: the channel to use for sending packets; `None` is usable
                for radio channel scans where we want to specify that the
                scan will happen on all channels. `None` is not allowed if the
                object is used for declaring where packets should be sent.
            scheme: the URI scheme to use when converting the configuration to
                a URI
        """
        self._address = Crazyradio.to_address(address) if address is not None else None
        self._channel = channel
        self._data_rate = data_rate
        self._scheme = str(scheme)

    @property
    def address(self) -> CrazyradioAddress | None:
        """The address to use when sending packets."""
        return self._address

    @property
    def channel(self) -> int | None:
        """The channel to use when sending packets."""
        return self._channel

    @property
    def data_rate(self) -> CrazyradioDataRate:
        """The data rate to use when sending packets."""
        return self._data_rate

    @property
    def is_full(self) -> bool:
        """Returns whether the configuration is fully specified."""
        return (
            self._address is not None
            and self._channel is not None
            and self._data_rate is not None
            and self._scheme is not None
        )

    @property
    def scheme(self) -> str:
        """The URI scheme to use when converting this configuration to a URI."""
        return self._scheme

    def replace(
        self,
        address: CrazyradioAddressLike | None = None,
        data_rate: CrazyradioDataRate | None = None,
        channel: int | None = None,
        scheme: str | None = None,
    ):
        """Replaces the address, the data rate and/or the channel in the
        configuration object and returns a new configuration object.
        """
        return self.__class__(
            address=address if address is not None else self._address,
            data_rate=data_rate if data_rate is not None else self._data_rate,
            channel=channel if channel is not None else self._channel,
            scheme=scheme if scheme is not None else self._scheme,
        )

    def to_uri(self, index: int = 0) -> str:
        """Converts the radio configuration to a string URI that can be
        passed to a CRTPDevice_ constructor.
        """
        parts = [f"{self.scheme}://{index}"]
        if self.channel is not None:
            parts.append(str(self.channel))
            if self.data_rate is not None:
                parts.append(str(self.data_rate))
                if self.address is not None:
                    parts.append(hexlify(self.address).upper().decode("ascii"))
        return "/".join(parts)

    def __eq__(self, other):
        return (self._data_rate, self._channel, self._address, self._scheme) == (
            other._data_rate,
            other._channel,
            other._address,
            other._scheme,
        )

    def __lt__(self, other):
        # Order is important here: we want RadioConfiguration objects to be
        # sortable in a way that same data rates are clustered together. This
        # is because it is faster to switch addresses than channels or data
        # rates, and we want the radio scans to be as fast as possible.
        return (self._data_rate, self._channel, self._address, self._scheme) < (
            other._data_rate,
            other._channel,
            other._address,
            other._scheme,
        )

    def __repr__(self):
        return (
            "{0.__class__.__name__}(address={0.address!r}, "
            "channel={0.channel!r}, "
            "data_rate={0.data_rate!r}, "
            "scheme={0.scheme!r})"
        ).format(self)


#: Type specification for objects that can be converted into a RadioConfiguration
RadioConfigurationLike: TypeAlias = RadioConfiguration | str


class Crazyradio:
    """Low-level driver object that is used for communication with the
    Crazyflie via a Crazyradio.

    This object is intended to be used as an asynchronous context manager as
    follows::

        device = await Crazyradio.detect_one()
        async with device as radio:
            response = await radio.send_and_receive_bytes(b"1234")
            if response and response.ack:
                print(repr(response.data))

    In the context, a background thread is running and managing the low-level
    communication with the device; you may call `radio.send_and_receive_bytes()`
    to send raw bytes to and receive raw bytes from the device. The thread is
    terminated when the execution exits the context.

    Note that you cannot receive data from the Crazyflie without sending some
    as the downstream is contained in the acknowledgment packets. If you need
    to receive data but you have nothing to say, send a CRTP null packet.

    If there is another thread that is already using the same device, the
    context blocks upon entering until the device becomes available.

    Crazyradio 2.0 dongles with firmware 5.1 or later are used in inline mode
    by default. In inline mode, the data rate, the channel, the address and the
    ack flag are sent in a header in front of each packet, and switching
    between devices needs no USB control transfers. Inline mode can be turned
    off with the ``inline_mode`` constructor argument or by setting the
    ``AIOCFLIB_CRAZYRADIO_INLINE_MODE`` environment variable to ``0``.
    """

    _ack_enabled: bool
    _arc: int
    _current_address: CrazyradioAddress | None
    _current_channel: int | None
    _current_configuration: RadioConfiguration | None
    _current_data_rate: CrazyradioDataRate | None
    _inline_mode: CrazyradioInlineMode
    _inline_mode_active_in_firmware: bool
    _firmware_data_rate_needs_reset: bool
    _inline_mode_requested: bool | None
    _version: float | None
    _version_tuple: tuple[int, int] | None
    _exit_stack: AsyncExitStack | None

    @classmethod
    async def detect_all(cls) -> Sequence[Crazyradio]:
        """Creates a list of low-level driver objects by scanning the USB buses
        for a suitable USB dongle.
        """
        devices = await to_thread.run_sync(_find_devices)
        return [cls(device) for device in devices]

    @classmethod
    async def detect_one(cls, *, index: int = 0) -> Crazyradio:
        """Creates a low-level driver object by scanning the USB buses for a
        suitable USB dongle, and selecting one based on the provided device
        index.

        Parameters:
            index: the index of the USB device to select if multiple dongles
                are connected

        Raises:
            NotFoundError: if there is no such device with the given index
        """
        devices = await to_thread.run_sync(_find_devices)
        try:
            device = devices[index]
        except IndexError:
            raise NotFoundError() from None
        return cls(device)

    @classmethod
    async def from_uri(cls, uri: str) -> Crazyradio:
        """Creates a low-level driver object from its URI representation.

        Only the device index is used from the URI; the remaining parts are
        ignored.
        """
        parts = parse_radio_uri(uri)
        return await cls.detect_one(index=parts["index"])

    to_address = to_radio_address

    def __init__(self, device: USBDevice, *, inline_mode: bool | None = None):
        """Constructor.

        Creates a low-level driver object that uses the specified USB device.

        Parameters:
            device: the USB device to use
            inline_mode: whether to use inline mode if the dongle supports it.
                `None` means to use inline mode unless the
                ``AIOCFLIB_CRAZYRADIO_INLINE_MODE`` environment variable is
                set to ``0``, ``false``, ``no`` or ``off``.
        """
        self._device = device

        self._ack_enabled = True
        self._arc = -1
        self._current_address = None
        self._current_channel = None
        self._current_configuration = None
        self._current_data_rate = None
        self._inline_mode = CrazyradioInlineMode.OFF
        self._inline_mode_active_in_firmware = False
        self._firmware_data_rate_needs_reset = False
        self._inline_mode_requested = inline_mode
        self._version = None
        self._version_tuple = None

        self._sender_thread_context = ThreadContext.create_worker(
            setup=self._configure_device, teardown=self._teardown_device
        )

        self._exit_stack = None

    @property
    def inline_mode(self) -> CrazyradioInlineMode:
        """Returns the inline mode that the driver uses with the dongle.

        This property returns a valid value only after you have connected to
        the USB device. It is ``CrazyradioInlineMode.OFF`` if the dongle does
        not support inline mode or if inline mode was turned off by the user.
        """
        return self._inline_mode

    @property
    def version(self) -> float | None:
        """Returns the version number of the associated device.

        This property returns a valid value only after you have connected to
        the USB device.
        """
        return self._version

    async def __aenter__(self):
        """Opens the driver object. This function must be called before you
        start using the driver.

        Starts an OS-level thread that will be responsible for managing
        communication over the given low-level device. Returns when the
        thread has been started.
        """
        assert self._exit_stack is None

        exit_stack = AsyncExitStack()

        try:
            await exit_stack.__aenter__()
            await exit_stack.enter_async_context(claim_device(self._device))
            sender = await exit_stack.enter_async_context(self._sender_thread_context)
            self._exit_stack = exit_stack
        finally:
            if self._exit_stack is None:
                await exit_stack.__aexit__(*exc_info())

        return _CfRadioCommunicator(sender, self)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        assert self._exit_stack is not None
        exit_stack = self._exit_stack
        self._exit_stack = None
        return await exit_stack.__aexit__(exc_type, exc_val, exc_tb)

    def _configure_device(self):
        """Configures the USB device when the worker thread starts.

        This function is executed in the worker thread.
        """
        device = self._device

        self._current_configuration = None
        self._inline_mode = CrazyradioInlineMode.OFF
        self._inline_mode_active_in_firmware = False
        self._firmware_data_rate_needs_reset = False
        self._version = None
        self._version_tuple = None

        version_tuple: tuple[int, int] | None
        if is_pyusb1:
            try:
                cfg = device.get_active_configuration()
            except USBError:
                cfg = None
            if cfg is None or cfg.bConfigurationValue != 1:
                device.set_configuration(1)
            handle = device
            version = float(f"{device.bcdDevice >> 8:x}.{device.bcdDevice & 0x0FF:x}")
            version_tuple = _parse_bcd_version(device.bcdDevice)
        else:
            handle = device.open()
            handle.setConfiguration(1)
            handle.claimInterface(0)
            version = float(device.deviceVersion)
            version_tuple = None

        if version < 0.3:
            raise RuntimeError("This driver requires Crazyradio firmware V0.3+")

        self._handle, self._version = handle, version
        self._version_tuple = version_tuple

        # Reset the dongle to power up settings
        self._set_data_rate(CrazyradioDataRate.DR_2MPS)
        self._set_channel(2)
        self._arc = -1
        if version >= 0.4:
            self._set_cont_carrier(False)
            self._set_address(b"\xe7" * 5)
            self._set_power(CrazyradioPower.P_0DBM)
            self._set_arc(3)
            self._set_ard_bytes(32)
            self._set_ack_enable(True)

        if self._should_try_inline_mode():
            self._inline_mode = self._try_to_enable_inline_mode()

    def _should_try_inline_mode(self) -> bool:
        """Returns whether the driver should try to turn on inline mode on the
        dongle after the dongle was reset.

        This function is executed in the worker thread.
        """
        requested = self._inline_mode_requested
        if requested is None:
            requested = _inline_mode_allowed_by_environment()
        return (
            requested
            and self._version_tuple is not None
            and self._version_tuple >= INLINE_MODE_MIN_VERSION
        )

    def _try_to_enable_inline_mode(self) -> CrazyradioInlineMode:
        """Tries to turn on inline mode on the dongle, preferring the mode that
        also reports the RSSI of acknowledgments.

        Firmware that does not support a mode stalls the request; this is
        treated as a sign that the mode is not supported.

        This function is executed in the worker thread.

        Returns:
            the inline mode that was turned on, or ``CrazyradioInlineMode.OFF``
            if the dongle does not support inline mode
        """
        for mode in (CrazyradioInlineMode.ON_WITH_RSSI, CrazyradioInlineMode.ON):
            try:
                self._set_inline_mode_in_firmware(mode)
            except USBError:
                continue

            # The settings in the inline header of the next packet will
            # overwrite the settings of the dongle. From now on, the cached
            # settings hold the values for the next inline header instead of
            # the settings of the dongle.
            self._current_configuration = None
            return mode

        return CrazyradioInlineMode.OFF

    def _set_inline_mode_in_firmware(self, mode: CrazyradioInlineMode) -> None:
        """Sends a control request to the dongle to set its inline mode.

        This function is executed in the worker thread.
        """
        send_vendor_setup(
            self._handle, CrazyradioConfigurationRequest.SET_INLINE_MODE, int(mode)
        )
        self._inline_mode_active_in_firmware = mode != CrazyradioInlineMode.OFF

    def _send_control_request(
        self,
        request: CrazyradioConfigurationRequest,
        value: int,
        index: int = 0,
        data: bytes | Sequence[int] = (),
        timeout: int = 1000,
    ) -> None:
        """Sends a vendor-specific control request to the dongle and keeps
        track of whether the request turned off inline mode in the firmware.

        This function is executed in the worker thread.
        """
        if request in _REQUESTS_DISABLING_INLINE_MODE:
            self._inline_mode_active_in_firmware = False
        send_vendor_setup(self._handle, request, value, index, data, timeout=timeout)

    def _teardown_device(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        tb: TracebackType | None,
    ):
        """Tears down the connection to the USB device when the worker thread
        exits.

        This function is executed in the worker thread.
        """
        if self._inline_mode_active_in_firmware:
            # Leave the dongle in its default mode for other programs
            try:
                self._set_inline_mode_in_firmware(CrazyradioInlineMode.OFF)
            except USBError:
                pass

        self._ack_enabled = True
        self._current_address = None
        self._current_channel = None
        self._current_configuration = None
        self._current_data_rate = None
        self._inline_mode = CrazyradioInlineMode.OFF
        self._inline_mode_active_in_firmware = False
        self._firmware_data_rate_needs_reset = False
        self._version = None
        self._version_tuple = None

        try:
            release_device(self._handle)
        finally:
            self._handle = None
            self._version = None

    def _configure(self, configuration: RadioConfiguration) -> None:
        """Sets the address, channel and data rate of the radio in a single
        call.

        This function also caches the last configuration object it was called
        with. If the current configuration object is the same as the last one
        and there were no manual changes to the address, channel and data
        rates in the meanwhile with the appropriate methods, the configuration
        step will be skipped to save some USB bandwidth.

        In inline mode, this function only records the settings for the header
        of the next packet and makes no USB call.
        """
        if configuration is not self._current_configuration:
            assert configuration.channel is not None
            assert configuration.address is not None

            self._set_data_rate(configuration.data_rate)
            self._set_channel(configuration.channel)
            self._set_address(configuration.address)
            self._current_configuration = configuration

    def _has_fw_scan(self) -> bool:
        """Returns whether the Crazyradio supports accelerated firmware-driven
        channel scans.
        """
        return self._version is not None and self._version >= 0.5

    def _set_ack_enable(self, enable: bool) -> None:
        """Sets whether acknowledgments are enabled on the radio.

        In inline mode, the setting is sent in the header of each packet
        instead of a control request.
        """
        enable = bool(enable)
        if not self._inline_mode:
            self._send_control_request(
                CrazyradioConfigurationRequest.ACK_ENABLE, int(enable)
            )
        self._ack_enabled = enable

    def _set_address(self, address: CrazyradioAddress) -> None:
        """Sets the address that the radio uses when sending packets.

        In inline mode, the address is sent in the header of each packet
        instead of a control request.

        Parameters:
            address: the radio address to set
        """
        if len(address) != 5:
            raise ValueError("the radio address must be 5 bytes long")

        if address != self._current_address:
            if not self._inline_mode:
                self._send_control_request(
                    CrazyradioConfigurationRequest.SET_RADIO_ADDRESS, 0, 0, address
                )
            self._current_address = address
            self._current_configuration = None

    def _set_arc(self, arc: int) -> None:
        """Sets the ACK retry count in a synchronous manner.

        Parameters:
            arc: the ACK retry count to use for subsequent packets
        """
        self._send_control_request(CrazyradioConfigurationRequest.SET_RADIO_ARC, arc)
        self._arc = arc

    def _set_ard_bytes(self, nbytes):
        """Sets the ACK retry delay time for radio communication, in
        terms of ACK payload bytes. The firmware will calculate and use the
        equivalent number of microseconds depending on the current data rate.

        Parameters:
            us: the ACK retry delay time to use for subsequent packets, in
                terms of ACK payload bytes
        """
        self._send_control_request(
            CrazyradioConfigurationRequest.SET_RADIO_ARD, 0x80 | nbytes
        )

    def _set_ard_time(self, us: int) -> None:
        """Sets the ACK retry delay time for radio communication, in
        microseconds.

        Parameters:
            us: the ACK retry delay time to use for subsequent packets, in
                microseconds
        """
        # Auto Retransmit Delay:
        # 0000 - Wait 250uS
        # 0001 - Wait 500uS
        # 0010 - Wait 750uS
        # ........
        # 1111 - Wait 4000uS

        # Round down, to value representing a multiple of 250uS
        t = max(min(int((us / 250) - 1), 0xF), 0)
        self._send_control_request(CrazyradioConfigurationRequest.SET_RADIO_ARD, t)

    def _set_channel(self, channel: int) -> None:
        """Sets the radio channel to be used in a synchronous manner.

        In inline mode, the channel is sent in the header of each packet
        instead of a control request.

        Parameters:
            channel: the channel on which subsequent packets will be sent
        """
        if channel < 0 or channel > 125:
            raise ValueError(f"Invalid channel: {channel}")
        if channel != self._current_channel:
            if not self._inline_mode:
                self._send_control_request(
                    CrazyradioConfigurationRequest.SET_RADIO_CHANNEL, channel
                )
            self._current_channel = channel
            self._current_configuration = None

    def _set_cont_carrier(self, active):
        """Enables or disables continuous carrier mode on the radio.

        In continuous carrier mode the radio transmit a constant sine wave at
        the currently set frequency (channel) and power. This is a test mode
        that can affect other 2.4GHz devices. It should only be used in a lab
        for testing purposes.
        """
        self._send_control_request(
            CrazyradioConfigurationRequest.SET_CONT_CARRIER, int(bool(active))
        )

    def _set_data_rate(self, data_rate: CrazyradioDataRate) -> None:
        """Sets the radio data rate to be used in a synchronous manner.

        In inline mode, the data rate is sent in the header of each packet
        instead of a control request.

        Parameters:
            data_rate: the data rate to use for subsequent packets
        """
        if data_rate != self._current_data_rate:
            if not self._inline_mode:
                self._send_control_request(
                    CrazyradioConfigurationRequest.SET_DATA_RATE, data_rate
                )
            self._current_data_rate = data_rate
            self._current_configuration = None

    def _set_power(self, power: CrazyradioPower) -> None:
        """Sets the radio power to be used in a synchronous manner.

        Parameters:
            power: the transmission power to use for subsequent packets
        """
        self._send_control_request(
            CrazyradioConfigurationRequest.SET_RADIO_POWER, power
        )

    def _scan(
        self,
        targets: list[RadioConfigurationLike] | None = None,
        address: None
        | (CrazyradioAddressLike | Iterable[CrazyradioAddressLike]) = None,
        packet: bytes = b"\xff\xff\xff",
    ) -> list[RadioConfiguration]:
        """Scans a selected combination of channels and data rates to detect
        devices listening on these channels.

        Parameters:
            targets: items specifying the data rates and channels to scan, or
                strings that contain ``radio://`` URIs that can be converted
                into data rates and channels. When omitted, it defaults to all
                combinations of channels and data rates.
            address: Crazyradio address to use when sending packets. `None`
                means to use the current address. A single address means to use
                the given address. An iterable of addresses means to scan all
                specified addresses. Integers are mapped to the five byte
                long address E7E7E7E7XX where XX is replaced by the integer.
            packet: packet to send during testing; defaults to the null CRTP
                packet, repeated three times

        Returns:
            a list containing the targets where a device was detected
        """
        result = []

        # If no targets are given, scan all channels and all data rates
        if targets is None:
            resolved_targets = [
                RadioConfiguration(data_rate=data_rate)
                for data_rate in CrazyradioDataRate
            ]
        else:
            resolved_targets = [RadioConfiguration.ensure(target) for target in targets]

        # If an address is given, replace all address-less targets with the
        # given address. If multiple addresses are given, replace all address-less
        # targets with a combination of each such target and address
        if address is not None:
            addresses = (
                list(address)
                if not isinstance(address, (CrazyradioAddress, int))
                else [address]
            )
            addresses = [Crazyradio.to_address(address) for address in addresses]

            new_targets: list[RadioConfiguration] = []
            for target in resolved_targets:
                if target.address is None:
                    new_targets.extend(
                        target.replace(address=address) for address in addresses
                    )
                else:
                    new_targets.append(target)

            resolved_targets = new_targets
            address = None

        # Check whether the target list contains a mixture of address-less and
        # address-based targets as this is not allowed
        has_addresses = any(target.address is not None for target in resolved_targets)
        if has_addresses:
            if any(target.address is None for target in resolved_targets):
                raise ValueError(
                    "mixing address-less targets with address-based targets is not supported"
                )

        for target in sorted(resolved_targets):
            if has_addresses:
                assert target.address is not None
                self._set_address(target.address)

            self._set_data_rate(target.data_rate)

            if target.channel is None:
                matches = self._scan_channels(packet=packet)
                result.extend(target.replace(channel=channel) for channel in matches)
            else:
                self._set_channel(target.channel)
                status = self._send_and_receive_bytes(packet)
                if status and status.ack:
                    result.append(target)

        return result

    def _scan_channels(
        self, first: int = 0, last: int = 125, packet: bytes = b"\xff\xff\xff"
    ) -> list[int]:
        """Scans all channels in the given channel range to detect devices
        listening on these channels.

        If the radio supports it, the scan will be executed by the firmware,
        switching channels as necessary. If the radio does not support it, the
        scan will fall back to a slower USB-driven scan where we explicitly
        switch channels one by one.

        In inline mode, the scan is USB-driven if the dongle can send packets
        with the current data rate in inline mode. Each packet carries its own
        channel, and the scan needs no control requests. For the other data
        rates, the firmware-driven scan is used after the data rate, address
        and ack setting were sent to the dongle with control requests.

        The data rate of the radio is left untouched during the scan.

        Parameters:
            first: first channel to test (inclusive)
            last: last channel to test (inclusive)
            packet: packet to send during testing; defaults to the null CRTP
                packet, repeated three times

        Returns:
            a list containing the indices of all the channels where a device
            was detected
        """

        if self._inline_mode:
            use_fw_scan = (
                self._has_fw_scan()
                and self._current_data_rate in _DATA_RATES_BROKEN_IN_INLINE_MODE
            )
        else:
            use_fw_scan = self._has_fw_scan()

        if use_fw_scan:
            if self._inline_mode:
                # The firmware-driven scan uses the settings of the dongle,
                # not the settings for the next inline header
                self._write_settings_to_firmware(self._ack_enabled)
            else:
                # The scan leaves the radio on an unknown channel
                self._current_channel = None
                self._current_configuration = None

            self._send_control_request(
                CrazyradioConfigurationRequest.SCAN_CHANNELS,
                first,
                last,
                packet,
                timeout=2000,  # apprently 1000 msec is not enough sometimes
            )
            result = list(
                get_vendor_setup(
                    self._handle, CrazyradioConfigurationRequest.SCAN_CHANNELS, 0, 0, 64
                )
            )

            # Workaround for USB bug, see Crazyradio issue #9
            if len(result) == 64:
                result.clear()
            return result

        else:  # Slow PC-driven scan
            result = []
            for i in range(first, last + 1):
                self._set_channel(i)
                status = self._send_and_receive_bytes(packet)
                if status and status.ack:
                    result.append(i)
            return result

    def _send_and_receive_bytes(
        self, data: bytes, *, ack: bool | None = None
    ) -> Acknowledgment | None:
        """Sends some data via the radio connection in a synchronous manner.

        This function is executed in the worker thread.

        Parameters:
            data: the data to send
            ack: whether to request an acknowledgment for this packet. `None`
                means to use the setting of the radio. Without an
                acknowledgment, the radio sends the packet only once. In
                inline mode, this setting costs nothing. Outside inline mode,
                it needs two extra control transfers if it differs from the
                setting of the radio. Outside inline mode, the host does not
                wait for packets without acknowledgments. Bursts of such
                packets can overrun the command queue of a Crazyradio 2.0,
                and the dongle may lose packets for up to about a second.

        Returns:
            the acknowledgment received from the radio, or `None` if no
            acknowledgment was received in time. Outside inline mode, the
            radio sends no reply for packets without acknowledgments, and the
            return value is always `None` for such packets.

        Raises:
            IOError: when the Crazyflie was disconnected
        """
        if ack is None:
            ack = self._ack_enabled
        else:
            ack = bool(ack)

        if self._inline_mode:
            return self._send_and_receive_bytes_inline(data, ack)

        if ack == self._ack_enabled:
            return self._send_and_receive_bytes_legacy(data, ack)

        previous = self._ack_enabled
        self._set_ack_enable(ack)
        try:
            return self._send_and_receive_bytes_legacy(data, ack)
        finally:
            self._set_ack_enable(previous)

    def _send_and_receive_bytes_legacy(
        self, data: bytes, ack: bool
    ) -> Acknowledgment | None:
        """Sends some data via the radio connection in a synchronous manner,
        with the current settings of the radio, outside inline mode.

        This function is executed in the worker thread.

        Parameters:
            data: the data to send
            ack: whether acknowledgments are enabled on the radio

        Returns:
            the acknowledgment received from the radio, or `None` if no
            acknowledgment was received in time or if acknowledgments are
            disabled
        """
        handle = self._handle
        assert handle is not None

        try:
            if is_pyusb1:
                handle.write(endpoint=1, data=data, timeout=1000)
                if not ack:
                    # The radio does not reply to packets sent without acks
                    return None
                response = handle.read(0x81, 64, timeout=1000)
            else:
                handle.bulkWrite(1, data, 1000)
                if not ack:
                    return None
                response = handle.bulkRead(0x81, 64, 1000)
            return Acknowledgment.from_array(response, arc=self._arc)
        except USBError:
            return None

    def _send_and_receive_bytes_inline(
        self, data: bytes, ack: bool
    ) -> Acknowledgment | None:
        """Sends some data via the radio connection in a synchronous manner,
        assuming that the dongle supports inline mode.

        The data rate, channel and address of the packet are taken from the
        current settings of the driver. The radio sends exactly one reply for
        each packet, even without acknowledgments.

        This function is executed in the worker thread.

        Parameters:
            data: the data to send
            ack: whether to request an acknowledgment for this packet

        Returns:
            the acknowledgment received from the radio, or `None` if no
            acknowledgment was received in time
        """
        handle = self._handle
        assert handle is not None

        address = self._current_address
        channel = self._current_channel
        data_rate = self._current_data_rate
        if address is None or channel is None or data_rate is None:
            raise RuntimeError("Radio must be configured before sending packets")

        if data_rate in _DATA_RATES_BROKEN_IN_INLINE_MODE:
            return self._send_and_receive_bytes_without_inline_header(data, ack)

        header = bytes(
            (
                INLINE_OUT_HEADER_LENGTH + len(data),
                (int(data_rate) & 0x03) | (0x10 if ack else 0),
                channel,
            )
        )
        packet = header + bytes(address) + bytes(data)

        try:
            if not self._inline_mode_active_in_firmware:
                if self._firmware_data_rate_needs_reset:
                    # Inline packets with 2M in the header keep the data rate
                    # of the radio. Set it to 2M before inline mode.
                    self._send_control_request(
                        CrazyradioConfigurationRequest.SET_DATA_RATE,
                        CrazyradioDataRate.DR_2MPS,
                    )
                    self._firmware_data_rate_needs_reset = False
                self._set_inline_mode_in_firmware(self._inline_mode)

            if is_pyusb1:
                handle.write(endpoint=1, data=packet, timeout=1000)
                response = handle.read(0x81, 64, timeout=1000)
            else:
                handle.bulkWrite(1, packet, 1000)
                response = handle.bulkRead(0x81, 64, 1000)
        except USBError:
            return None

        return Acknowledgment.from_inline_array(
            response,
            arc=self._arc,
            with_rssi=self._inline_mode is CrazyradioInlineMode.ON_WITH_RSSI,
        )

    def _send_and_receive_bytes_without_inline_header(
        self, data: bytes, ack: bool
    ) -> Acknowledgment | None:
        """Sends a packet in inline mode with control requests instead of an
        inline header.

        This is a workaround for data rates that the dongle cannot send in
        inline mode. The control requests turn off inline mode in the firmware.
        The next inline packet turns it on again.

        This function is executed in the worker thread.
        """
        self._write_settings_to_firmware(ack)
        return self._send_and_receive_bytes_legacy(data, ack)

    def _write_settings_to_firmware(self, ack: bool) -> None:
        """Sends the data rate, channel and address for the next packet, and
        the given ack setting, to the dongle with control requests in inline
        mode.

        The control requests turn off inline mode in the firmware. The next
        inline packet turns it on again.

        This function is executed in the worker thread.
        """
        data_rate = self._current_data_rate
        channel = self._current_channel
        address = self._current_address
        if address is None or channel is None or data_rate is None:
            raise RuntimeError("Radio must be configured before sending packets")

        self._firmware_data_rate_needs_reset = True
        self._send_control_request(
            CrazyradioConfigurationRequest.SET_DATA_RATE, data_rate
        )
        self._send_control_request(
            CrazyradioConfigurationRequest.SET_RADIO_CHANNEL, channel
        )
        self._send_control_request(
            CrazyradioConfigurationRequest.SET_RADIO_ADDRESS, 0, 0, address
        )
        self._send_control_request(CrazyradioConfigurationRequest.ACK_ENABLE, int(ack))

    def _configure_send_and_receive_bytes(
        self, configuration: RadioConfiguration, data: bytes, *, ack: bool | None = None
    ) -> Acknowledgment | None:
        """Shortcut for a common use-case that arises frequently: configure the
        radio link, then send a single packet and wait for the acknowledgment.

        This function is executed in the worker thread.

        Parameters:
            configuration: the configuration to establish
            data: the data to send
            ack: whether to request an acknowledgment for this packet. See
                `_send_and_receive_bytes()` for details.

        Returns:
            the acknowledgment received from the radio, or `None` if no
            acknowledgment was received in time

        Raises:
            IOError: when the Crazyflie was disconnected
        """
        self._configure(configuration)
        return self._send_and_receive_bytes(data, ack=ack)


class _CfRadioCommunicator:
    """Object that is returned when entering a Crazyradio context and that allows
    us to send packets to and receive packets from the radio connection.

    The object essentially proxies all relevant methods to the underlying
    Crazyradio_ object such that the methods are executed by the worker thread.

    This is an internal class; you do not need to construct it yourself.
    """

    configure_send_and_receive_bytes: Callable[..., Awaitable[Acknowledgment | None]]
    send_and_receive_bytes: Callable[..., Awaitable[Acknowledgment | None]]

    def __init__(self, sender, radio: Crazyradio):
        """Constructor.

        Parameters:
            sender: an async function that can be used to send a method execution
                request to the outbound worker thread
            radio: the Crazyradio object that constructed this instance
        """

        self._configuration_lock = Lock()
        self._radio = radio
        self._sender = sender

        def create_proxy_for(name):
            target = getattr(radio, "_" + name)

            @wraps(target)
            async def proxy(*args, **kwds):
                try:
                    return await sender(target, *args, **kwds)
                except Full:
                    raise OSError(
                        "Request queue to radio outbound thread is full"
                    ) from None

            return proxy

        methods = (
            "configure_send_and_receive_bytes",
            "scan",
            "scan_channels",
            "send_and_receive_bytes",
            "set_ack_enable",
            "set_arc",
            "set_ard_bytes",
            "set_ard_time",
            "set_cont_carrier",
            "set_power",
        )

        for name in methods:
            setattr(self, name, create_proxy_for(name))

    @property
    def inline_mode(self) -> CrazyradioInlineMode:
        """Returns the inline mode that the driver uses with the dongle."""
        return self._radio.inline_mode

    @asynccontextmanager
    async def configure(self, configuration: RadioConfiguration):
        """Configures the radio address, channel and data rate according to
        the given configuration object, and establishes a context. While the
        context is open, any other tasks trying to call `configure()` will
        block upon entering the context.

        This ensures that tasks do not step on each other's foot by modifying
        the address, channel or data rate without other tasks knowing about it.

        Parameters:
            configuration: the configuration to establish
        """
        async with self._configuration_lock:
            try:
                await self._sender(self._radio._configure, configuration)
            except Full:
                raise OSError(
                    "Request queue to radio outbound thread is full"
                ) from None
            yield


async def test():
    device = await Crazyradio.detect_one()
    async with device as radio:
        targets = await radio.scan(address=1)
        if not targets:
            print("No Crazyflie found")
        else:
            # \xfd\x01 sends a "get version" command to the link control port
            async with radio.configure(targets[0]):
                response = await radio.send_and_receive_bytes(b"\xfd\x01")
                print(repr(response))


if __name__ == "__main__":
    import trio

    trio.run(test)
