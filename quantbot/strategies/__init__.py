from quantbot.strategies.base import Signal, Strategy  # noqa: F401
from quantbot.strategies.trend_following import TrendFollowing  # noqa: F401
from quantbot.strategies.mean_reversion import MeanReversion  # noqa: F401
from quantbot.strategies.momentum import MomentumBreakout  # noqa: F401
from quantbot.strategies.selector import StrategySelector, detect_regime  # noqa: F401

ALL_STRATEGIES = {
    TrendFollowing.name: TrendFollowing,
    MeanReversion.name: MeanReversion,
    MomentumBreakout.name: MomentumBreakout,
}


def make_strategy(name: str):
    if name in ("auto", "selector"):
        return StrategySelector()
    if name in ALL_STRATEGIES:
        return ALL_STRATEGIES[name]()
    raise ValueError(f"Unknown strategy {name!r}. Known: auto, {', '.join(ALL_STRATEGIES)}")
