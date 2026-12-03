from __future__ import annotations

from enum import IntEnum
from math import ceil
from struct import Struct
from zlib import crc32

from anyio import open_file

from aiocflib.utils import chunkify

from .types import (
    BootloaderCommand,
    BootloaderProtocolVersion,
    CallableProgressHandler,
    ProgressHandler,
    TQDMStyleProgresdhandler,
)

__all__ = ("BootloaderTarget", "BootloaderTargetType")


class BootloaderTargetType(IntEnum):
    """Enum representing the CPU targets that the bootloader can flash with a
    new firmware.
    """

    NRF51 = 0xFE
    STM32 = 0xFF

    @property
    def description(self) -> str:
        """Returns a human-readable description of the CPU target."""
        return _target_descriptions.get(self, "Unknown")

    @classmethod
    def from_string(cls, name: str | BootloaderTargetType):
        if isinstance(name, cls):
            return name

        assert isinstance(name, str)
        name = name.lower()

        for key, value in _target_descriptions.items():
            if value.lower() == name:
                return key

        raise ValueError(f"no such bootloader target: {name!r}")


_target_descriptions = {
    BootloaderTargetType.NRF51: "nRF51",
    BootloaderTargetType.STM32: "STM32",
}


class BootloaderTarget:
    """Class representing a flashing target for the Crazyflie bootloader.

    This value class is populated from a response to the ``GET_TARGET_INFO``
    command of the bootloader.

    Attributes:
        id: the identifier of the flashing target in the bootloader
        protocol_version: the bootloader protocol version
        page_size: the page size of the flashing process, in bytes
        buffer_pages: number of pages in the flashing buffer
        flash_pages: number of pages in the flash memory where we can write
        start_page: the first page where we can write the firmware
        cpu_id: the CPU ID of the target CPU
        version: the version of the bootloader itself, e.g. ``1.0.0`` or
            ``1.0.0+dev``, or ``None`` if the target does not report it. Only
            the nRF51 bootloader reports it.
    """

    id: BootloaderTargetType
    protocol_version: BootloaderProtocolVersion
    page_size: int
    buffer_pages: int
    flash_pages: int
    start_page: int
    cpu_id: bytes
    version: str | None

    _load_buffer_command_struct = Struct("<BBHH")
    _read_buffer_command_struct = Struct("<BBHH")
    _read_command_struct = Struct("<BBHH")
    _write_command_struct = Struct("<BB")
    _write_command_params_struct = Struct("<HHH")
    _target_struct = Struct("<HHHH12s")
    _version_struct = Struct("<HBB")
    _page_crc_command_struct = Struct("<BBH")
    _range_crc_command_struct = Struct("<BBII")
    _crc_response_struct = Struct("<I")

    _LOAD_BUFFER_CHUNK_SIZE = 25
    _READ_FLASH_CHUNK_SIZE = 25

    @classmethod
    def from_bytes(cls, owner, id: BootloaderTargetType, data: bytes):
        """Constructs a BootloaderTarget_ instance from its raw byte-level
        representation in the appropriate CRTP packet.

        Parameters:
            owner: the bootloader instance that owns this target
            id: the bootloader target type that was used when sending the
                CRTP packet whose response we are decoding
            data: the data section of the CRTP response, without the command
                bytes

        Returns:
            an appropriately constructed BootloaderTarget_ instance
        """
        result = cls(owner, id)

        (
            page_size,
            buffer_pages,
            flash_pages,
            start_page,
            cpu_id,
        ) = cls._target_struct.unpack(data[: cls._target_struct.size])

        offset = cls._target_struct.size
        if len(data) > offset:
            protocol_version = BootloaderProtocolVersion.from_byte(data[offset])
        else:
            protocol_version = BootloaderProtocolVersion.UNKNOWN

        offset += 1
        if len(data) >= offset + cls._version_struct.size:
            major, minor, patch = cls._version_struct.unpack_from(data, offset)
            suffix = "+dev" if major & 0x8000 else ""
            version = f"{major & 0x7FFF}.{minor}.{patch}{suffix}"
        else:
            version = None

        result.page_size = page_size
        result.buffer_pages = buffer_pages
        result.flash_pages = flash_pages
        result.start_page = start_page
        result.cpu_id = cpu_id
        result.protocol_version = protocol_version
        result.version = version

        return result

    def __init__(self, owner, id: BootloaderTargetType):
        """Constructor."""
        self._bootloader = owner

        self.id = id
        self.protocol_version = BootloaderProtocolVersion.UNKNOWN
        self.page_size = 0
        self.buffer_pages = 0
        self.flash_pages = 0
        self.start_page = 0
        self.cpu_id = b""
        self.version = None

    def __str__(self):
        result = [
            f"Target info: {self.id.description} (0x{self.id:X})",
            "Flash pages: {0.flash_pages} | Page size: {0.page_size} | "
            "Buffer pages: {0.buffer_pages} | Start page: {0.start_page}".format(self),
            "{0.max_firmware_size_in_kbytes} KBytes of flash available for firmware image.".format(
                self
            ),
        ]
        return "\n".join(result)

    @property
    def has_crc_commands(self) -> bool:
        """Returns whether the target can compute CRC32 checksums of its flash
        memory with ``get_page_crc32()`` and ``get_range_crc32()``.
        """
        return self.protocol_version.has_crc_commands

    @property
    def buffer_size(self) -> int:
        """Returns the size of the upload buffer on this target, in bytes."""
        return self.buffer_pages * self.page_size

    @property
    def firmware_address(self) -> int:
        """Address where the firmware should be written in the flash memory."""
        return self.start_page * self.page_size

    @property
    def flash_size(self) -> int:
        """Returns the size of the flash memory available for the firmware image
        on this target, in bytes.
        """
        return self.flash_pages * self.page_size

    @property
    def flash_size_in_kbytes(self) -> int:
        """Returns the size of the flash memory available for the firmware image
        on this target, in KBytes.
        """
        return self.flash_size // 1024

    @property
    def max_firmware_size(self) -> int:
        """Returns the size of the flash memory available for the firmware image
        on this target, in bytes.
        """
        return self.flash_size - self.firmware_address

    @property
    def max_firmware_size_in_kbytes(self) -> int:
        """Returns the size of the flash memory available for the firmware image
        on this target, in KBytes.
        """
        return self.max_firmware_size // 1024

    async def read_flash(
        self,
        address: int = 0,
        length: int = -1,
        *,
        on_progress: ProgressHandler | None = None,
    ) -> bytes:
        """Reads the given number of bytes from the given address of the flash
        memory of the target.

        Parameters:
            address: the address to read from
            length: the maximum number of bytes to read. Negative numbers mean
                to read everything until the end of the flash memory.
            on_progress: function to call periodically with the number of bytes
                read in each iteration

        Returns:
            the contents of the flash memory, starting from the given address.
        """
        if address < 0:
            raise ValueError("address cannot be negative")

        result = []
        to_read = length if length >= 0 else (self.flash_size - address)

        # Special support for tqdm progress bars
        if isinstance(on_progress, TQDMStyleProgresdhandler):
            on_progress.reset(to_read)
        update_progress = self._get_progress_handler(on_progress)

        while to_read > 0:
            page, offset = divmod(address, self.page_size)
            data = await self._bootloader.run_bootloader_command(
                command=self._read_command_struct.pack(
                    self.id, BootloaderCommand.READ_FLASH, page, offset
                )
            )
            result.append(data)

            bytes_read = len(data)
            address += bytes_read
            to_read -= bytes_read

            if update_progress:
                update_progress(bytes_read)

            if bytes_read < self._READ_FLASH_CHUNK_SIZE:
                # end of flash
                break

        return b"".join(result)

    async def get_page_crc32(self, page: int) -> int:
        """Returns the CRC32 of a single page of the flash memory of the target.

        The checksum is the same as the one returned by ``zlib.crc32()``.
        Requires bootloader protocol version 0x11 or later.

        Parameters:
            page: the index of the page, counted from the start of the flash
                memory

        Raises:
            RuntimeError: if the bootloader does not handle the command
            ValueError: if the page is outside of the flash memory
        """
        self._ensure_crc_commands()
        response = await self._bootloader.run_bootloader_command(
            command=self._page_crc_command_struct.pack(
                self.id, BootloaderCommand.PAGE_CRC, page
            )
        )
        return self._parse_crc_response(response, f"page {page}")

    async def get_range_crc32(self, address: int, length: int) -> int:
        """Returns the CRC32 of a byte range of the flash memory of the target.

        The checksum is the same as the one returned by ``zlib.crc32()``.
        Requires bootloader protocol version 0x11 or later.

        Parameters:
            address: the start of the range, counted from the start of the
                flash memory
            length: the number of bytes in the range

        Raises:
            RuntimeError: if the bootloader does not handle the command
            ValueError: if the range is not fully inside the flash memory
        """
        self._ensure_crc_commands()
        response = await self._bootloader.run_bootloader_command(
            command=self._range_crc_command_struct.pack(
                self.id, BootloaderCommand.RANGE_CRC, address, length
            ),
            # Checksumming the whole flash takes about 0.4 s
            timeout=2,
        )
        return self._parse_crc_response(response, f"range {address:#x}+{length:#x}")

    async def verify_firmware(self, firmware: bytes | str) -> bool:
        """Returns whether the firmware area of the flash memory of the target
        starts with the given firmware.

        This method compares CRC32 checksums, so it does not read the flash
        memory back. Requires bootloader protocol version 0x11 or later.

        Parameters:
            firmware: the firmware to compare with. When it is a string, it is
                treated as the name of a file containing the firmware. When it
                is a bytes object, it is treated as the firmware itself.
        """
        firmware = await self._load_firmware(firmware)
        observed = await self.get_range_crc32(self.firmware_address, len(firmware))
        return observed == crc32(firmware)

    async def read_firmware(
        self, length: int = -1, *, on_progress: ProgressHandler | None = None
    ) -> bytes:
        """Reads the given number of bytes from the firmware area of the flash
        memory of the target.

        Parameters:
            length: the maximum number of bytes to read. Negative numbers mean
                to read everything until the end of the flash memory.
            on_progress: function to call periodically with the number of bytes
                read in each iteration

        Returns:
            the contents of the flash memory, starting from the given address.
        """
        return await self.read_flash(
            self.firmware_address, length, on_progress=on_progress
        )

    async def write_flash(
        self,
        address: int,
        data: bytes,
        *,
        on_progress: ProgressHandler | None = None,
    ) -> None:
        """Writes some data at the given address into the flash memory of the
        target.

        Parameters:
            address: the address to write the data to. Right now it must point
                to the start of a page on the flash memory.
            data: the data to write
            on_progress: function to call periodically with the number of bytes
                written during the operation
        """
        if address % self.page_size:
            raise ValueError("write_flash() address must point to the start of a page")

        # Special support for tqdm progress bars
        if isinstance(on_progress, TQDMStyleProgresdhandler):
            on_progress.reset(len(data))
        update_progress = self._get_progress_handler(on_progress)

        for start, size in chunkify(0, len(data), step=self.buffer_size):
            await self._fill_buffer_with(
                data[start : (start + size)], on_progress=update_progress
            )
            await self._flush_buffer_to_flash(address, size)

            address += size

    async def write_firmware(
        self,
        firmware: bytes | str,
        *,
        on_progress: ProgressHandler | None = None,
    ) -> None:
        """Writes the given data to the firmware area of the flash memory of
        the target.

        Parameters:
            firmware: the firmware to write. When it is a string, it is treated
                as the name of a file containing the firmware. When it is a
                bytes object, it is treated as the firmware itself.
            on_progress: function to call periodically with the number of bytes
                written during the operation
        """
        firmware = await self._load_firmware(firmware)
        await self.write_flash(self.firmware_address, firmware, on_progress=on_progress)

    def _ensure_crc_commands(self) -> None:
        if not self.has_crc_commands:
            raise RuntimeError(
                f"the bootloader of the {self.id.description} target does not "
                f"handle CRC commands (protocol version: "
                f"{self.protocol_version.name})"
            )

    @staticmethod
    async def _load_firmware(firmware: bytes | str) -> bytes:
        if isinstance(firmware, str):
            async with await open_file(firmware, "rb") as fp:
                firmware = await fp.read()

        assert isinstance(firmware, bytes)
        return firmware

    @classmethod
    def _parse_crc_response(cls, response: bytes, what: str) -> int:
        """Parses the part of a ``PAGE_CRC`` or ``RANGE_CRC`` response after
        the echoed request: the CRC32, then an error byte. Bootloaders built
        before 2026-10-08 do not send the error byte in ``PAGE_CRC`` responses.
        """
        size = cls._crc_response_struct.size
        if len(response) < size:
            raise RuntimeError(f"invalid CRC response for {what}")

        if len(response) > size and response[size] != 0:
            raise ValueError(f"{what} is outside of the flash memory")

        (result,) = cls._crc_response_struct.unpack_from(response)
        return result

    async def _fill_buffer_with(
        self,
        data: bytes,
        *,
        validate: bool = False,
        on_progress: CallableProgressHandler | None = None,
    ) -> None:
        """Fills the upload buffer on the target with the given data.

        Parameters:
            data: the data to write into the buffer
        """
        assert len(data) <= self.buffer_size

        # First we fill the entire buffer, then, if we need to validate the
        # result, we validate in one batch after uploading. This is to ensure
        # that the Crazyflie has time to process the inbound packets before we
        # start reading the buffer back.
        for start, size in chunkify(0, len(data), step=self._LOAD_BUFFER_CHUNK_SIZE):
            page, offset = divmod(start, self.page_size)
            to_write = data[start : (start + size)]
            await self._bootloader.send_bootloader_packet(
                self._load_buffer_command_struct.pack(
                    self.id, BootloaderCommand.LOAD_BUFFER, page, offset
                )
                + to_write
            )

            if on_progress:
                on_progress(size)

        # Now we validate if needed
        if validate:
            errors = []
            for index, (start, size) in enumerate(
                chunkify(0, len(data), step=self._LOAD_BUFFER_CHUNK_SIZE)
            ):
                page, offset = divmod(start, self.page_size)
                expected = data[start : (start + size)]

                observed = await self._bootloader.run_bootloader_command(
                    command=self._read_buffer_command_struct.pack(
                        self.id, BootloaderCommand.READ_BUFFER, page, offset
                    ),
                    timeout=0.1,
                )

                if observed[:size] != expected:
                    from hexdump import hexdump

                    print("Tried to upload:")
                    hexdump(expected)
                    print()
                    print("Currently in buffer:")
                    hexdump(observed[:size])
                    print()

                    errors.append(index)

            if errors:
                print(repr(errors))
                raise OSError("failed to update buffer")

    async def _flush_buffer_to_flash(self, start: int, size: int) -> None:
        start, remainder = divmod(start, self.page_size)
        assert remainder == 0

        num_pages = int(ceil(size / self.page_size))

        # Note that we use a timeout of 2.5 seconds here and we don't re-send
        # this packet. This is intentional; sometimes the flash request takes
        # more than one second, and the STM32 bootloader has a problem with
        # re-sent flash requests.
        result = await self._bootloader.run_bootloader_command(
            command=self._write_command_struct.pack(
                self.id, BootloaderCommand.WRITE_FLASH
            ),
            data=self._write_command_params_struct.pack(0, start, num_pages),
            timeout=2.5,
            attempts=3,
        )

        if len(result) < 2:
            raise OSError("invalid response from flash write request")

        done = result[0] > 0
        status = result[1]

        if status == 1:
            raise OSError("invalid write request sent to target")
        elif status == 2:
            raise OSError("failed to erase sector in flash memory")
        elif status == 3:
            raise OSError("failed to write new data into flash memory")
        elif status > 0:
            raise OSError(f"unknown error (code = {status})")
        elif not done:
            raise OSError("target says write is not done but returned no error code")

    @staticmethod
    def _get_progress_handler(
        on_progress: ProgressHandler | None,
    ) -> CallableProgressHandler | None:
        if isinstance(on_progress, TQDMStyleProgresdhandler):
            return on_progress.update
        else:
            return on_progress
