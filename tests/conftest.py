"""Test environment: isolated temp database, synthetic data, fixed token.

Set BEFORE any quantbot import resolves settings (get_settings is lazy,
so setting os.environ here at collection time is sufficient).
"""
import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="quantbot_test_")
os.environ["QB_DATABASE_URL"] = "sqlite:///" + _tmp.replace("\\", "/") + "/test.db"
os.environ["QB_DATA_PROVIDER"] = "synthetic"
os.environ["QB_API_TOKEN"] = "test-token"

import pytest  # noqa: E402

from quantbot.data.synthetic import generate_ohlcv  # noqa: E402


@pytest.fixture(scope="session")
def trending_up_df():
    return generate_ohlcv("XAUUSD", timeframe="1h", seed=1,
                          regime_sequence=[("range", 300), ("trend_up", 1200)])


@pytest.fixture(scope="session")
def ranging_df():
    return generate_ohlcv("XAUUSD", timeframe="1h", seed=2,
                          regime_sequence=[("range", 1500)])


@pytest.fixture(scope="session")
def mixed_df():
    return generate_ohlcv("XAUUSD", bars=6000, timeframe="1h", seed=11)
