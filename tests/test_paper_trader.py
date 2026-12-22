from app.services.paper_trader import PositionState, RiskConfig, evaluate_exit_rules


def test_stop_loss_triggers_exit() -> None:
    pos = PositionState(
        entry_price=1000.0,
        highest_price=1000.0,
        stop_loss_price=970.0,
        take_profit_price=1060.0,
    )
    risk = RiskConfig(stop_loss_pct=3.0, take_profit_pct=6.0, trailing_stop_pct=2.5)

    decision = evaluate_exit_rules(pos, current_price=968.0, risk=risk)
    assert decision.should_exit is True
    assert decision.reason == "STOP_LOSS"


def test_take_profit_triggers_exit() -> None:
    pos = PositionState(
        entry_price=1000.0,
        highest_price=1020.0,
        stop_loss_price=970.0,
        take_profit_price=1060.0,
    )
    risk = RiskConfig(stop_loss_pct=3.0, take_profit_pct=6.0, trailing_stop_pct=None)

    decision = evaluate_exit_rules(pos, current_price=1062.0, risk=risk)
    assert decision.should_exit is True
    assert decision.reason == "TAKE_PROFIT"


def test_trailing_stop_activates_ratchets_and_triggers() -> None:
    pos = PositionState(
        entry_price=1000.0,
        highest_price=1000.0,
        stop_loss_price=970.0,
        take_profit_price=None,
    )
    risk = RiskConfig(
        stop_loss_pct=3.0,
        take_profit_pct=None,
        trailing_stop_pct=2.5,
        trailing_activation_pct=2.0,
    )

    # +1% ainda não ativa o trailing stop
    d1 = evaluate_exit_rules(pos, current_price=1010.0, risk=risk)
    assert d1.should_exit is False
    assert d1.updated_trailing_active is False

    # +5% ativa o trailing stop em 1050 * (1 - 0.025) = 1023.75
    pos.highest_price = d1.updated_highest_price
    d2 = evaluate_exit_rules(pos, current_price=1050.0, risk=risk)
    assert d2.should_exit is False
    assert d2.updated_trailing_active is True
    assert round(d2.updated_trailing_stop_price or 0.0, 2) == 1023.75

    # Recuo até 1020 aciona o trailing stop com lucro garantido
    pos.highest_price = d2.updated_highest_price
    pos.trailing_active = d2.updated_trailing_active
    pos.trailing_stop_price = d2.updated_trailing_stop_price
    d3 = evaluate_exit_rules(pos, current_price=1020.0, risk=risk)
    assert d3.should_exit is True
    assert d3.reason == "TRAILING_STOP"
