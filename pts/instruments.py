"""PyVISA drivers. One class per instrument, SCPI strings in one place.

The same classes open a virtual resource (TCPIP::127.0.0.1::5025::SOCKET) or a
real one (GPIB0::20::INSTR, TCPIP::192.168.1.10::inst0::INSTR); only the
resource string in the station config changes.
"""
from __future__ import annotations

import pyvisa
from pyvisa.errors import VisaIOError


class InstrumentError(RuntimeError):
    """An instrument rejected a command, did not answer, or answered out of turn."""


class ScpiInstrument:
    def __init__(self, resource: str, rm: pyvisa.ResourceManager | None = None, timeout_ms: int = 5000):
        self.resource = resource
        self.rm = rm or pyvisa.ResourceManager("@py")
        self.inst = self.rm.open_resource(
            resource, read_termination="\n", write_termination="\n", timeout=timeout_ms
        )

    # ------------------------------------------------------------ the error queue
    def errors(self, max_entries: int = 20) -> list[str]:
        """Read the instrument's error queue until it reports 0 (no error). Reading empties it."""
        out = []
        for _ in range(max_entries):
            entry = self.inst.query("SYST:ERR?").strip()
            if entry.split(",")[0].strip().lstrip("+") in ("0", "-0"):
                break
            out.append(entry)
        return out

    def check_errors(self, context: str = "") -> None:
        """Raise if the error queue holds anything (and empty it)."""
        errs = self.errors()
        if errs:
            raise InstrumentError(f"{self.resource}: {context or 'error queue'}: {'; '.join(errs)}")

    def _drain(self, wait_ms: int = 200) -> list[str]:
        """Read and discard answers still waiting in the input buffer (late or unasked for)."""
        stale, saved = [], self.inst.timeout
        self.inst.timeout = wait_ms
        try:
            while True:
                stale.append(self.inst.read().strip())
        except VisaIOError:
            pass
        finally:
            self.inst.timeout = saved
        return stale

    # ------------------------------------------------------------ commands and queries
    def write(self, cmd: str) -> None:
        """Send a command, wait until the instrument has carried it out, then read its error queue.

        The *OPC? query blocks until the command is done, so a reading taken next on
        ANOTHER instrument (the power meter after a laser step) cannot overtake it.
        It does not show whether the command was accepted: a real instrument answers
        *OPC? with 1 even after rejecting the command before it, and only records the
        rejection in its error queue. So the queue is read after every write.

        If the answer is not 1, an earlier answer was still waiting in the buffer and
        every reply from here on would be one line late. The buffer is drained and the
        queue read before raising, so the connection is usable again afterwards.
        """
        try:
            reply = self.inst.query(cmd + ";*OPC?").strip()
        except VisaIOError:
            stale = self._drain()
            raise InstrumentError(f"{self.resource}: no answer to {cmd!r}; late: {stale}; "
                                  f"queue: {self.errors()}") from None
        if reply != "1":
            stale = self._drain()
            raise InstrumentError(f"{self.resource}: {cmd!r} answered {reply!r} instead of 1 "
                                  f"(late: {stale}; queue: {self.errors()})")
        self.check_errors(repr(cmd))

    def query(self, cmd: str) -> str:
        """Ask and read one answer. A query the instrument rejects gets no answer at all,
        so a timeout here means: look in the error queue."""
        try:
            return self.inst.query(cmd).strip()
        except VisaIOError:
            stale = self._drain()
            raise InstrumentError(f"{self.resource}: no answer to {cmd!r}; late: {stale}; "
                                  f"queue: {self.errors()}") from None

    def query_float(self, cmd: str) -> float:
        reply = self.query(cmd)
        try:
            return float(reply)
        except ValueError:
            stale = self._drain()
            raise InstrumentError(f"{self.resource}: {cmd!r} answered {reply!r}, not a number "
                                  f"(late: {stale}; queue: {self.errors()})") from None

    def idn(self) -> str:
        return self.query("*IDN?")

    def close(self) -> None:
        self.inst.close()


class TunableLaser(ScpiInstrument):
    def set_wavelength(self, nm: float) -> None:
        self.write(f":SOUR:WAV {nm:.4f}NM")

    def wavelength(self) -> float:
        return self.query_float(":SOUR:WAV?")

    def set_power_dbm(self, dbm: float) -> None:
        self.write(f":SOUR:POW {dbm:.3f}DBM")

    def output(self, on: bool) -> None:
        self.write(f":OUTP {1 if on else 0}")


class PowerMeter(ScpiInstrument):
    def set_cal_wavelength(self, nm: float) -> None:
        self.write(f":SENS:POW:WAV {nm:.3f}NM")

    def read_dbm(self, channel: int) -> float:
        return self.query_float(f":SENS{channel}:POW?")

    def read_all_dbm(self, channels) -> list[float]:
        return [self.read_dbm(c) for c in channels]


class SMU(ScpiInstrument):
    def set_compliance(self, channel: int, volts: float) -> None:
        self.write(f":SOUR{channel}:VOLT:LIM {volts:.3f}")

    def set_current(self, channel: int, amps: float) -> None:
        self.write(f":SOUR{channel}:CURR {amps:.6e}")

    def output(self, channel: int, on: bool) -> None:
        self.write(f":OUTP{channel} {1 if on else 0}")

    def measure_voltage(self, channel: int) -> float:
        return self.query_float(f":MEAS{channel}:VOLT?")

    def measure_current(self, channel: int) -> float:
        return self.query_float(f":MEAS{channel}:CURR?")


class Prober:
    """Prober / chuck. Real probers have their own protocols and their own way of reporting
    errors; the virtual one speaks SCPI-like text with an SCPI error queue."""

    def __init__(self, resource: str, rm: pyvisa.ResourceManager | None = None):
        self._i = ScpiInstrument(resource, rm)

    def idn(self) -> str:
        return self._i.idn()

    def load_die(self, wafer: str, die: str) -> None:
        self._i.write(f":MOVE:DIE {wafer},{die}")

    def select_bank(self, bank: int) -> None:
        self._i.write(f":MOVE:BANK {bank}")

    def align(self) -> None:
        self._i.write(":ALIGN")

    def contact(self) -> bool:
        return self._i.query(":CONT?") == "1"

    def check_errors(self, context: str = "") -> None:
        self._i.check_errors(context)

    def close(self) -> None:
        self._i.close()
