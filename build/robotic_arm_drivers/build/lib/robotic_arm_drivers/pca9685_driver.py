"""
pca9685_driver.py — Low-level PCA9685 I2C driver for Jetson Orin Nano.

Uses smbus2 for direct register access (no Adafruit/Blinka dependency,
works without root on JetPack 6).

Reference: PCA9685 datasheet — NXP Semiconductors.
"""

import time
import logging

logger = logging.getLogger(__name__)

# ─── PCA9685 Register Map ───────────────────────────────────────────
_MODE1 = 0x00
_MODE2 = 0x01
_PRESCALE = 0xFE
_LED0_ON_L = 0x06
_LED0_ON_H = 0x07
_LED0_OFF_L = 0x08
_LED0_OFF_H = 0x09

# MODE1 bits
_SLEEP = 0x10
_ALLCALL = 0x01
_AI = 0x20       # auto-increment

# MODE2 bits
_OUTDRV = 0x04


class PCA9685:
    """
    Low-level PCA9685 PWM driver over I2C (smbus2).

    Parameters
    ----------
    bus : int
        I2C bus number (7 on Jetson Orin Nano pins 3/5).
    address : int
        I2C address (default 0x40).
    frequency : int
        PWM frequency in Hz (50 for hobby servos).
    """

    def __init__(self, bus: int = 7, address: int = 0x40, frequency: int = 50):
        self.address = address
        self.bus_num = bus
        self._bus = None
        self._last_pulse = {}  # channel → last written pulse (skip redundant writes)

        try:
            from smbus2 import SMBus
            self._bus = SMBus(bus)
            self._init_device(frequency)
            logger.info(
                f"PCA9685 initialized: bus={bus}, addr=0x{address:02X}, freq={frequency}Hz"
            )
        except Exception as e:
            logger.error(f"PCA9685 init failed: {e}")
            self._bus = None
            raise

    def _init_device(self, frequency: int):
        """Reset PCA9685 and set PWM frequency."""
        # Reset: set sleep mode
        self._write_reg(_MODE1, _SLEEP | _ALLCALL)
        time.sleep(0.005)

        # Set prescale for desired frequency
        # prescale = round(25MHz / (4096 * freq)) - 1
        prescale = round(25_000_000 / (4096 * frequency)) - 1
        self._write_reg(_PRESCALE, prescale)

        # Wake up with auto-increment enabled
        self._write_reg(_MODE1, _AI | _ALLCALL)
        time.sleep(0.005)  # oscillator startup time

        # Set output driver mode (totem pole)
        mode2 = self._read_reg(_MODE2)
        self._write_reg(_MODE2, mode2 | _OUTDRV)

    def set_pwm(self, channel: int, pulse_us: float):
        """
        Set PWM pulse width on a channel.

        Parameters
        ----------
        channel : int
            PCA9685 channel (0-15).
        pulse_us : float
            Pulse width. For 50Hz, the range is roughly 100-500
            (mapping to ~0.5ms–2.5ms, standard servo range).
            NOTE: We use the app.py convention where pulse values
            are in "PCA9685 ticks at 50Hz" not microseconds.
        """
        if self._bus is None:
            return

        # Skip redundant writes
        if self._last_pulse.get(channel) == int(pulse_us):
            return
        self._last_pulse[channel] = int(pulse_us)

        # Convert pulse value to PCA9685 register values.
        # Pulse values (100-600) are raw PCA9685 ticks — write directly.
        # This matches the original servo_controller.py formula:
        #   duty_cycle = int(p * 65535 / 4096)
        #   off = duty_cycle >> 4   →  which simplifies to: off ≈ p
        p = int(pulse_us)
        duty_cycle = int(p * 65535 / 4096)
        on = 0
        off = duty_cycle >> 4

        reg_base = _LED0_ON_L + 4 * channel
        self._write_reg(reg_base, on & 0xFF)
        self._write_reg(reg_base + 1, (on >> 8) & 0x0F)
        self._write_reg(reg_base + 2, off & 0xFF)
        self._write_reg(reg_base + 3, (off >> 8) & 0x0F)

    def set_all_pwm(self, pulse_dict: dict):
        """Set PWM for multiple channels: {channel: pulse}."""
        for ch, pulse in pulse_dict.items():
            self.set_pwm(ch, pulse)

    def shutdown(self):
        """Disable all PWM outputs and close I2C bus."""
        if self._bus is not None:
            try:
                # Set all channels OFF
                for ch in range(16):
                    reg_base = _LED0_ON_L + 4 * ch
                    self._write_reg(reg_base, 0)
                    self._write_reg(reg_base + 1, 0)
                    self._write_reg(reg_base + 2, 0)
                    self._write_reg(reg_base + 3, 0)
                # Enter sleep mode
                self._write_reg(_MODE1, _SLEEP)
                self._bus.close()
            except Exception as e:
                logger.warning(f"PCA9685 shutdown error: {e}")
            finally:
                self._bus = None

    @property
    def is_connected(self) -> bool:
        return self._bus is not None

    def _write_reg(self, reg: int, value: int):
        self._bus.write_byte_data(self.address, reg, value & 0xFF)

    def _read_reg(self, reg: int) -> int:
        return self._bus.read_byte_data(self.address, reg)

    def __del__(self):
        self.shutdown()
