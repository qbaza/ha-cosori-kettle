"""The Cosori Kettle BLE integration."""
from __future__ import annotations

import logging
from time import monotonic

from homeassistant.components import bluetooth
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady

from .const import CONF_DEVICE_ID, CONF_REGISTRATION_KEY, RECONNECT_INTERVAL, SETUP_RETRY_DEADLINES
from .coordinator import CosoriKettleCoordinator

__version__ = "1.0.0"

_LOGGER = logging.getLogger(__name__)

PLATFORMS: list[Platform] = [
    Platform.CLIMATE,
    Platform.NUMBER,
    Platform.SENSOR,
    Platform.BINARY_SENSOR,
    Platform.SWITCH,
]


class KettleSetupRetry(ConfigEntryNotReady):
    """Request a setup retry with a delay on Home Assistant versions that honor it."""

    def __init__(self, message: str, retry_after: float) -> None:
        super().__init__(message)
        self.retry_after = retry_after


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up Cosori Kettle BLE from a config entry."""
    device_id = entry.data[CONF_DEVICE_ID]
    address = device_id  # MAC address

    # Get registration key from config entry
    registration_key_hex = entry.data.get(CONF_REGISTRATION_KEY)
    if not registration_key_hex:
        # Migration case: old entries don't have key
        _LOGGER.error(
            "No registration key found in config entry. "
            "Please remove and re-add this device."
        )
        raise ConfigEntryNotReady(
            "Registration key missing. Please reconfigure the device."
        )

    try:
        registration_key = bytes.fromhex(registration_key_hex)
    except ValueError:
        _LOGGER.error("Invalid registration key format in config entry")
        raise ConfigEntryNotReady("Invalid registration key format")

    # Older Home Assistant versions and startup callbacks can retry early.
    retry_deadlines: dict[str, float] = hass.data.setdefault(SETUP_RETRY_DEADLINES, {})
    now = monotonic()
    remaining = retry_deadlines.get(entry.entry_id, now) - now
    if remaining > 0:
        raise KettleSetupRetry("Waiting to reconnect to the kettle", remaining)

    try:
        ble_device = bluetooth.async_ble_device_from_address(hass, address, connectable=True)
        if ble_device is None:
            raise ConfigEntryNotReady(f"Could not find Cosori Kettle with address {address}")
        coordinator = CosoriKettleCoordinator(hass, ble_device, registration_key)
        await coordinator.async_start()
    except ConfigEntryAuthFailed:
        retry_deadlines.pop(entry.entry_id, None)
        raise
    except ConfigEntryNotReady as err:
        retry_deadlines[entry.entry_id] = monotonic() + RECONNECT_INTERVAL
        raise KettleSetupRetry(str(err), RECONNECT_INTERVAL) from err

    retry_deadlines.pop(entry.entry_id, None)
    entry.runtime_data = coordinator

    # Forward to platforms
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)

    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a config entry."""
    # Unload platforms
    if unload_ok := await hass.config_entries.async_unload_platforms(entry, PLATFORMS):
        coordinator: CosoriKettleCoordinator = entry.runtime_data
        await coordinator.async_stop()

    return unload_ok


async def async_remove_entry(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Clear any pending setup cooldown when Home Assistant removes the entry."""
    hass.data.get(SETUP_RETRY_DEADLINES, {}).pop(entry.entry_id, None)


async def async_remove_config_entry_device(
    hass: HomeAssistant, entry: ConfigEntry, device_entry
) -> bool:
    """Remove a config entry from a device."""
    return True
