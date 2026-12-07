import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "research"))

from features import BASE, HURST
from portfolio_backtest import (
    CostSchedule,
    MissingPointInTimeMembershipError,
    OuterFold,
    StrategyConfig,
    TimeWindow,
    classify_nifty_regimes,
    generate_calibrated_oof_forecasts,
    load_membership,
    nested_walk_forward,
    simulate_portfolio,
    sensitivity_analysis,
    validate_calibrated_forecasts,
    validate_membership,
    write_results_separately,
)


def _membership(symbol="aaa", valid_to=None):
    return pd.DataFrame({
        "symbol": [symbol],
        "valid_from": ["2024-01-01"],
        "valid_to": [valid_to],
    })


def _prices(days):
    rows = []
    stock_open = [100, 100, 110, 120, 125, 130]
    stock_close = [100, 105, 115, 125, 128, 130]
    for i, date in enumerate(days):
        rows.extend([
            {
                "date": date, "symbol": "aaa", "open": stock_open[i],
                "close": stock_close[i], "volume": 100000,
            },
            {
                "date": date, "symbol": "nifty 50", "open": 10000 + i * 10,
                "close": 10005 + i * 10, "volume": 0,
            },
        ])
    return pd.DataFrame(rows)


def _forecast(signal_date, probability=0.9):
    signal_date = pd.Timestamp(signal_date)
    return pd.DataFrame([{
        "signal_date": signal_date,
        "symbol": "aaa",
        "probability": probability,
        "model_train_end": signal_date - pd.Timedelta(days=200),
        "train_label_end": signal_date - pd.Timedelta(days=180),
        "calibration_start": signal_date - pd.Timedelta(days=100),
        "calibration_end": signal_date - pd.Timedelta(days=35),
        "calibration_label_end": signal_date - pd.Timedelta(days=5),
    }])


def _forecast_series(dates, probability=0.9):
    return pd.concat(
        [_forecast(date, probability) for date in dates],
        ignore_index=True,
    )


def test_missing_membership_file_fails_closed(tmp_path):
    with pytest.raises(MissingPointInTimeMembershipError, match="not a valid historical substitute"):
        load_membership(tmp_path / "missing_membership.csv")


def test_overlapping_membership_intervals_are_rejected():
    with pytest.raises(ValueError, match="Overlapping membership intervals"):
        validate_membership(pd.DataFrame({
            "symbol": ["aaa", "aaa"],
            "valid_from": ["2020-01-01", "2020-06-01"],
            "valid_to": ["2020-06-01", None],
        }))


def test_delivery_cost_schedule_includes_each_statutory_charge_and_dp():
    costs = CostSchedule()
    buy = costs.charge(100_000, "buy")
    sell = costs.charge(100_000, "sell")

    assert buy["stt"] == pytest.approx(100)
    assert buy["stamp_duty"] == pytest.approx(15)
    assert buy["exchange"] == pytest.approx(3.07)
    assert buy["sebi"] == pytest.approx(0.10)
    assert buy["gst"] == pytest.approx(0.18 * (3.07 + 0.10 + 0.0001))
    assert buy["dp"] == 0
    assert sell["stt"] == pytest.approx(100)
    assert sell["stamp_duty"] == 0
    assert sell["dp"] == pytest.approx(15.34)


def test_cost_schedule_rejects_negative_charges():
    with pytest.raises(ValueError, match="non-negative"):
        CostSchedule(stt_buy_rate=-0.001)


def test_calibrated_forecasts_reject_label_overlap_with_signal_date():
    forecast = _forecast("2024-01-02")
    forecast.loc[0, "calibration_label_end"] = pd.Timestamp("2024-01-02")

    with pytest.raises(ValueError, match="overlap their signal date"):
        validate_calibrated_forecasts(forecast)


def test_forecast_labels_cannot_reach_the_consumed_holdout():
    forecast = _forecast("2025-12-01")
    forecast["label_end"] = pd.Timestamp("2026-01-05")

    with pytest.raises(ValueError, match="cannot consume the 2026 holdout"):
        validate_calibrated_forecasts(forecast)


def test_signal_executes_next_open_and_fees_apply_to_actual_notional():
    days = pd.bdate_range("2024-01-02", periods=6)
    prices = _prices(days)
    costs = CostSchedule(
        brokerage_rate=0.01,
        stt_buy_rate=0,
        stt_sell_rate=0,
        nse_transaction_rate=0,
        sebi_rate=0,
        stamp_buy_rate=0,
        gst_rate=0,
        ipft_rate=0,
        dp_charge_inr=0,
    )
    result = simulate_portfolio(
        _forecast(days[0]),
        prices,
        _membership(),
        StrategyConfig(
            entry_threshold=0.6,
            exit_threshold=0.4,
            holding_sessions=2,
            position_size=0.5,
            max_positions=1,
        ),
        costs=costs,
        slippage_bps=0,
        initial_capital=1000,
        start_date=days[0],
        end_date=days[-1],
    )

    trade = result["trades"][0]
    assert trade["entry_date"] == days[1].strftime("%Y-%m-%d")
    assert trade["exit_date"] == days[3].strftime("%Y-%m-%d")
    assert trade["entry_price"] == 100
    assert trade["fees"] == pytest.approx(11)
    assert result["metrics"]["total_fees"] == pytest.approx(11)
    assert result["metrics"]["nifty_price_index_buy_hold"]["total_return"] > 0


def test_execution_uses_next_nifty_session_not_next_available_symbol_row():
    days = pd.bdate_range("2024-01-02", periods=6)
    prices = _prices(days)
    saturday = days[3] + pd.Timedelta(days=1)
    prices = pd.concat([
        prices,
        pd.DataFrame([{
            "date": saturday,
            "symbol": "aaa",
            "open": 118,
            "close": 119,
            "volume": 100000,
        }]),
    ], ignore_index=True)
    result = simulate_portfolio(
        _forecast(days[3]),
        prices,
        _membership(),
        StrategyConfig(
            entry_threshold=0.6,
            exit_threshold=0.4,
            holding_sessions=20,
            position_size=0.5,
            max_positions=1,
        ),
        slippage_bps=0,
        initial_capital=1000,
        start_date=days[0],
        end_date=days[-1],
    )

    assert result["trades"][0]["entry_date"] == days[4].strftime("%Y-%m-%d")


def test_missing_next_session_execution_quote_fails_explicitly():
    days = pd.bdate_range("2024-01-02", periods=6)
    prices = _prices(days)
    prices = prices.loc[
        ~((prices["date"] == days[1]) & (prices["symbol"] == "aaa"))
    ]

    with pytest.raises(ValueError, match="No next-session execution quote"):
        simulate_portfolio(
            _forecast(days[0]),
            prices,
            _membership(),
            StrategyConfig(
                entry_threshold=0.6,
                exit_threshold=0.4,
                holding_sessions=2,
                position_size=0.5,
                max_positions=1,
            ),
            start_date=days[0],
            end_date=days[-1],
        )


def test_final_session_liquidates_positions_with_sell_costs():
    days = pd.bdate_range("2024-01-02", periods=6)
    result = simulate_portfolio(
        _forecast(days[0]),
        _prices(days),
        _membership(),
        StrategyConfig(
            entry_threshold=0.6,
            exit_threshold=0.4,
            holding_sessions=20,
            position_size=0.5,
            max_positions=1,
        ),
        slippage_bps=0,
        initial_capital=1000,
        start_date=days[0],
        end_date=days[-1],
    )

    assert result["trades"][-1]["exit_reason"] == "scheduled_final_liquidation"
    assert result["trades"][-1]["fees"] > 0


def test_nonmember_signal_is_not_traded_after_membership_ends():
    days = pd.bdate_range("2024-01-02", periods=6)
    result = simulate_portfolio(
        _forecast(days[0]),
        _prices(days),
        _membership(valid_to=days[0]),
        StrategyConfig(
            entry_threshold=0.6,
            exit_threshold=0.4,
            holding_sessions=2,
            position_size=0.5,
            max_positions=1,
        ),
        slippage_bps=0,
        initial_capital=1000,
        start_date=days[0],
        end_date=days[-1],
    )

    assert result["trades"] == []


def test_oof_generation_rejects_members_without_price_history():
    row = {
        "date": pd.Timestamp("2020-01-02"),
        "symbol": "aaa",
        "up20": 1.0,
        "fwd20": 0.01,
    }
    row.update({name: 0.0 for name in set(BASE + HURST)})
    frame = pd.DataFrame([row])
    membership = pd.DataFrame({
        "symbol": ["aaa", "former_member"],
        "valid_from": ["2020-01-01", "2010-01-01"],
        "valid_to": [None, "2019-12-31"],
    })

    with pytest.raises(ValueError, match="without price/features"):
        generate_calibrated_oof_forecasts(frame, membership)


def test_oof_generation_does_not_use_2026_price_labels():
    dates = pd.bdate_range("2015-01-01", "2026-12-31")
    values = np.arange(len(dates))
    data = {
        "date": dates,
        "symbol": "aaa",
        "up20": (values % 2).astype(float),
        "fwd20": np.where(values % 2, 0.01, -0.01),
    }
    for index, name in enumerate(set(BASE + HURST)):
        data[name] = np.sin(values / (index + 2))
    frame = pd.DataFrame(data)

    forecasts = generate_calibrated_oof_forecasts(
        frame,
        pd.DataFrame({
            "symbol": ["aaa"],
            "valid_from": ["2015-01-01"],
            "valid_to": [None],
        }),
        first_test_year=2025,
        last_test_year=2025,
    )

    assert forecasts["signal_date"].max().year == 2025
    assert forecasts["label_end"].max() < pd.Timestamp("2026-01-01")


def test_nested_validation_requires_purged_inner_windows():
    forecast = _forecast("2024-01-02")
    with pytest.raises(ValueError, match="not purged from outer test"):
        nested_walk_forward(
            forecast,
            pd.DataFrame(),
            _membership(),
            [
                OuterFold(
                    test_start="2024-04-01",
                    test_end="2024-04-30",
                    inner_windows=(TimeWindow("2024-01-01", "2024-03-10"),),
                )
            ],
            [
                StrategyConfig(
                    entry_threshold=0.6,
                    exit_threshold=0.4,
                    holding_sessions=20,
                    position_size=0.1,
                    max_positions=5,
                )
            ],
        )


def test_nested_validation_rejects_overlapping_inner_windows():
    with pytest.raises(ValueError, match="Inner validation windows cannot overlap"):
        nested_walk_forward(
            _forecast("2024-01-02"),
            pd.DataFrame(),
            _membership(),
            [
                OuterFold(
                    test_start="2024-06-01",
                    test_end="2024-07-01",
                    inner_windows=(
                        TimeWindow("2024-01-01", "2024-03-01"),
                        TimeWindow("2024-02-01", "2024-04-01"),
                    ),
                )
            ],
            [
                StrategyConfig(
                    entry_threshold=0.6,
                    exit_threshold=0.4,
                    holding_sessions=20,
                    position_size=0.1,
                    max_positions=5,
                )
            ],
        )


def test_nested_validation_selects_only_a_candidate_that_passes_inner_windows():
    days = pd.bdate_range("2023-01-02", "2023-10-02")
    rows = []
    for index, date in enumerate(days):
        stock = 100 * (1.005 ** index)
        nifty = 10000 * (1.001 ** index)
        rows.extend([
            {
                "date": date, "symbol": "aaa", "open": stock,
                "close": stock, "volume": 100000,
            },
            {
                "date": date, "symbol": "nifty 50", "open": nifty,
                "close": nifty, "volume": 0,
            },
        ])
    forecasts = _forecast_series(days)
    costs = CostSchedule(
        stt_buy_rate=0,
        stt_sell_rate=0,
        nse_transaction_rate=0,
        sebi_rate=0,
        stamp_buy_rate=0,
        gst_rate=0,
        ipft_rate=0,
        dp_charge_inr=0,
    )
    result = nested_walk_forward(
        forecasts,
        pd.DataFrame(rows),
        pd.DataFrame({
            "symbol": ["aaa"],
            "valid_from": ["2023-01-01"],
            "valid_to": [None],
        }),
        [
            OuterFold(
                test_start="2023-08-15",
                test_end="2023-10-02",
                inner_windows=(TimeWindow("2023-01-02", "2023-06-30"),),
            )
        ],
        [
            StrategyConfig(
                entry_threshold=0.6,
                exit_threshold=0.4,
                holding_sessions=2,
                position_size=0.1,
                max_positions=1,
            ),
            StrategyConfig(
                entry_threshold=0.95,
                exit_threshold=0.4,
                holding_sessions=2,
                position_size=0.1,
                max_positions=1,
            ),
        ],
        costs=costs,
        slippage_bps=0,
        minimum_trades=1,
        minimum_positive_fold_share=1,
        maximum_inner_drawdown=0.25,
    )

    fold = result["folds"][0]
    assert fold["selected_config"]["entry_threshold"] == 0.6
    assert fold["selection_status"] == "selected"
    assert fold["outer_metrics"] is not None
    assert fold["outer_trades"]
    assert fold["outer_equity_curve"] is not None
    assert fold["candidate_evidence"][1]["eligible"] is False
    expected_metrics = {
        "cagr", "sharpe", "sortino", "maximum_drawdown", "calmar",
        "turnover", "win_rate", "profit_factor", "net_expectancy",
        "regime_metrics", "nifty_price_index_buy_hold",
    }
    assert expected_metrics.issubset(fold["outer_metrics"])


def test_sensitivity_analysis_runs_cost_and_slippage_scenarios():
    days = pd.bdate_range("2024-01-02", periods=6)
    rows = sensitivity_analysis(
        _forecast(days[0]),
        _prices(days),
        _membership(),
        StrategyConfig(
            entry_threshold=0.6,
            exit_threshold=0.4,
            holding_sessions=2,
            position_size=0.5,
            max_positions=1,
        ),
        start_date=days[0],
        end_date=days[-1],
        cost_multipliers=(1.0,),
        slippage_scenarios_bps=(0.0, 5.0),
    )

    assert len(rows) == 2
    assert [row["slippage_bps_per_side"] for row in rows] == [0.0, 5.0]
    assert rows[1]["metrics"]["total_slippage_cost"] > 0


def test_results_writer_refuses_to_overwrite(tmp_path):
    destination = tmp_path / "results.json"
    destination.write_text('{"existing": true}', encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        write_results_separately({"new": True}, destination)

    assert destination.read_text(encoding="utf-8") == '{"existing": true}'


def test_results_writer_serializes_complete_simulation_output(tmp_path):
    days = pd.bdate_range("2024-01-02", periods=6)
    result = simulate_portfolio(
        _forecast(days[0]),
        _prices(days),
        _membership(),
        StrategyConfig(
            entry_threshold=0.6,
            exit_threshold=0.4,
            holding_sessions=2,
            position_size=0.5,
            max_positions=1,
        ),
        start_date=days[0],
        end_date=days[-1],
    )
    destination = write_results_separately(result, tmp_path / "run.json")
    saved = json.loads(destination.read_text(encoding="utf-8"))

    assert len(saved["equity_curve"]) == 6
    assert saved["equity_curve"][0]["date"] == days[0].isoformat()
    assert saved["trades"]


def test_regime_labels_are_lagged_and_include_insufficient_history():
    days = pd.bdate_range("2020-01-01", periods=160)
    close = 100 * np.cumprod(np.full(len(days), 1.002))
    prices = pd.DataFrame({
        "date": days,
        "symbol": "nifty 50",
        "open": close,
        "close": close,
        "volume": 0,
    })
    regimes = classify_nifty_regimes(prices)

    assert regimes.loc[0, "regime"] == "insufficient_history"
    assert regimes.loc[len(regimes) - 1, "regime"] == "bull"
