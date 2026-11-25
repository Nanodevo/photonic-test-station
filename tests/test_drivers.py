"""The drivers against a private virtual rack: rejected commands, rejected queries,
answers that arrive out of turn. Each test checks that the error is reported AND
that the next command still gets its own answer."""
import socket

import pytest

from pts import virtual_rack
from pts.instruments import InstrumentError, PowerMeter, TunableLaser


def _free_ports(n):
    socks = [socket.socket() for _ in range(n)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


@pytest.fixture
def rack():
    ports = dict(zip(virtual_rack.PORTS, _free_ports(4)))
    r, servers = virtual_rack.start(ports=ports)
    r.dut.load("W01", "D07")
    res = virtual_rack.resources(ports=ports)
    laser = TunableLaser(res["laser"], timeout_ms=300)
    pm = PowerMeter(res["power_meter"], timeout_ms=300)
    yield laser, pm
    laser.close()
    pm.close()
    for srv in servers.values():
        srv.shutdown()
        srv.server_close()


def test_rejected_command_raises_with_its_scpi_error(rack):
    laser, _ = rack
    laser.set_wavelength(1551.0)
    with pytest.raises(InstrumentError, match="-113"):
        laser.write(":SOUR:WAVX 1552NM")          # a header the laser does not know
    assert laser.wavelength() == 1551.0           # the next query gets its own answer
    assert laser.errors() == []                   # and the queue was emptied by the check


def test_rejected_query_raises_after_the_timeout(rack):
    _, pm = rack
    with pytest.raises(InstrumentError, match="-222"):
        pm.read_dbm(9)                            # the meter has six channels
    assert isinstance(pm.read_dbm(6), float)


def test_answer_out_of_turn_is_drained(rack):
    laser, _ = rack
    laser.inst.write("*IDN?")                     # an answer nobody reads stays in the buffer
    with pytest.raises(InstrumentError, match="instead of 1"):
        laser.set_wavelength(1553.0)
    assert laser.wavelength() == 1553.0           # back in step: the command was carried out


def test_clean_commands_leave_the_queue_empty(rack):
    laser, pm = rack
    laser.set_power_dbm(0.0)
    laser.output(True)
    laser.set_wavelength(1550.0)
    pm.read_all_dbm(range(1, 7))
    laser.check_errors()
    pm.check_errors()
