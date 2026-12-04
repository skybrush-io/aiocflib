"""Tests for the broadcaster."""

from contextlib import asynccontextmanager

from pytest import fixture, mark

from aiocflib.crtp import broadcaster as broadcaster_module
from aiocflib.crtp.broadcaster import Broadcaster
from aiocflib.drivers.crazyradio import CrazyradioInlineMode, RadioConfiguration

pytestmark = mark.anyio


@fixture
def anyio_backend():
    return "trio"


class FakeRadio:
    """Fake shared radio that records the packets sent through it."""

    def __init__(self, inline_mode: CrazyradioInlineMode):
        self.inline_mode = inline_mode
        self.sent: list[tuple[RadioConfiguration, bytes, bool | None]] = []

    async def configure_send_and_receive_bytes(self, configuration, data, *, ack=None):
        self.sent.append((configuration, data, ack))


@fixture(params=[CrazyradioInlineMode.ON_WITH_RSSI, CrazyradioInlineMode.OFF])
def radio(monkeypatch, request) -> FakeRadio:
    radio = FakeRadio(request.param)

    @asynccontextmanager
    async def fake_shared_crazyradio(index: int):
        yield radio

    monkeypatch.setattr(broadcaster_module, "SharedCrazyradio", fake_shared_crazyradio)
    return radio


async def test_default_ack_depends_on_inline_mode(radio: FakeRadio):
    async with Broadcaster("radio://0/80/2M") as broadcaster:
        await broadcaster.send_bytes(b"\xff")
        await broadcaster.send_packet(port=13, data=b"\x01")

    # Without acks in inline mode; with acks otherwise because the host cannot
    # pace packets without acks outside inline mode
    expected = not radio.inline_mode
    assert [ack for _, _, ack in radio.sent] == [expected, expected]
    assert radio.sent[0][0].address == b"\xff\xe7\xe7\xe7\xe7"
    assert radio.sent[1][1] == b"\xdc\x01"


async def test_broadcasts_with_ack(radio: FakeRadio):
    async with Broadcaster("radio://0/80/2M", ack=True) as broadcaster:
        await broadcaster.send_bytes(b"\xff")
        await broadcaster.send_bytes(b"\xff", ack=False)
        await broadcaster.send_packet(port=13, data=b"\x01")

    assert [ack for _, _, ack in radio.sent] == [True, False, True]


async def test_broadcasts_without_ack(radio: FakeRadio):
    async with Broadcaster("radio://0/80/2M", ack=False) as broadcaster:
        await broadcaster.send_bytes(b"\xff")
        await broadcaster.send_bytes(b"\xff", ack=True)

    assert [ack for _, _, ack in radio.sent] == [False, True]


async def test_single_broadcast_with_explicit_ack(radio: FakeRadio):
    async with Broadcaster("radio://0/80/2M") as broadcaster:
        await broadcaster.send_packet(port=13, data=b"\x01", ack=True)
        await broadcaster.send_packet(port=13, data=b"\x01", ack=False)

    assert [ack for _, _, ack in radio.sent] == [True, False]
