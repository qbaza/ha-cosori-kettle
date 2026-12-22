"""Test retry behavior at the Home Assistant setup boundary."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady

from custom_components.cosori_kettle_ble import async_remove_entry, async_setup_entry
from custom_components.cosori_kettle_ble.const import CONF_DEVICE_ID, CONF_REGISTRATION_KEY


@pytest.fixture
def setup_entry():
    """Create a kettle entry for setup tests."""
    return SimpleNamespace(
        entry_id="kettle",
        data={CONF_DEVICE_ID: "AA:BB:CC:DD:EE:FF", CONF_REGISTRATION_KEY: "00" * 16},
    )


@pytest.mark.asyncio
async def test_setup_retries_without_looking_up_bluetooth_early(setup_entry):
    """Keep one deadline across setup calls, including older HA retry callbacks."""
    hass = MagicMock(data={})
    hass.config_entries.async_forward_entry_setups = AsyncMock()
    with (
        patch("custom_components.cosori_kettle_ble.monotonic", return_value=0) as clock,
        patch(
            "custom_components.cosori_kettle_ble.bluetooth.async_ble_device_from_address",
            return_value=None,
        ) as lookup_device,
        patch("custom_components.cosori_kettle_ble.CosoriKettleCoordinator") as coordinator,
    ):
        with pytest.raises(ConfigEntryNotReady, match="Could not find") as unavailable:
            await async_setup_entry(hass, setup_entry)
        assert unavailable.value.retry_after == 300

        clock.return_value = 299
        with pytest.raises(ConfigEntryNotReady, match="Waiting to reconnect") as waiting:
            await async_setup_entry(hass, setup_entry)
        assert waiting.value.retry_after == 1
        lookup_device.assert_called_once()

        clock.return_value = 300
        lookup_device.return_value = MagicMock()
        coordinator.return_value.async_start = AsyncMock()
        assert await async_setup_entry(hass, setup_entry)

    assert lookup_device.call_count == 2
    assert setup_entry.runtime_data is coordinator.return_value


@pytest.mark.asyncio
async def test_setup_preserves_reauth_after_a_failed_first_refresh(setup_entry):
    """Schedule transient first-refresh failures and let reauth propagate once eligible."""
    hass = MagicMock(data={})
    auth_failure = ConfigEntryAuthFailed("Registration rejected")
    with (
        patch("custom_components.cosori_kettle_ble.monotonic", return_value=0) as clock,
        patch("custom_components.cosori_kettle_ble.bluetooth.async_ble_device_from_address"),
        patch("custom_components.cosori_kettle_ble.CosoriKettleCoordinator") as coordinator,
    ):
        coordinator.return_value.async_start = AsyncMock(
            side_effect=[ConfigEntryNotReady("No recent valid kettle status"), auth_failure]
        )

        with pytest.raises(ConfigEntryNotReady, match="No recent valid kettle status") as failure:
            await async_setup_entry(hass, setup_entry)
        assert failure.value.retry_after == 300

        clock.return_value = 300
        with pytest.raises(ConfigEntryAuthFailed) as reauth:
            await async_setup_entry(hass, setup_entry)
        assert reauth.value is auth_failure


@pytest.mark.asyncio
async def test_removing_entry_clears_setup_deadline(setup_entry):
    """Drop retry bookkeeping for entries removed while setup is waiting."""
    hass = MagicMock(data={})
    with patch(
        "custom_components.cosori_kettle_ble.bluetooth.async_ble_device_from_address",
        return_value=None,
    ) as lookup_device:
        with pytest.raises(ConfigEntryNotReady, match="Could not find"):
            await async_setup_entry(hass, setup_entry)

        await async_remove_entry(hass, setup_entry)

        with pytest.raises(ConfigEntryNotReady, match="Could not find"):
            await async_setup_entry(hass, setup_entry)

    assert lookup_device.call_count == 2
