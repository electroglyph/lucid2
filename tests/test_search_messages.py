from types import SimpleNamespace

import pytest

from lucid2.search import runner


def test_switch_overridden_by_zero(capsys):
    runner.Settings(sparrow_trials=0)
    assert not capsys.readouterr().err
    assert not runner.Settings(sparrow=True, sparrow_trials=0).sparrow
    assert "sparrow_trials=0" in capsys.readouterr().err


def test_missing_sparrow_windows(capsys):
    settings = runner.Settings(sparrow_trials=300, joint_writers=False, reasoning_calibration=False)
    plan = SimpleNamespace(sparrow_trials=0, plan_counts={})
    session = SimpleNamespace()
    runner._check_plan(settings, session, plan, 10, False)
    error = capsys.readouterr().err
    assert "0/300 SPARROW" in error and "token-aligned" in error
    assert "fresh" not in error
    session.sparrow_sites = (1,)
    with pytest.raises(ValueError, match="0/300 SPARROW"):
        runner._check_plan(settings, session, plan, 0, True)
    plan.sparrow_trials = 300
    runner._check_plan(settings, session, plan, 10, False)
    assert not capsys.readouterr().err


def test_joint_and_reasoning_messages_follow_measured_plan(capsys):
    settings = runner.Settings(joint_writers=True, reasoning_calibration=True)
    plan = SimpleNamespace(plan_counts={})
    session = SimpleNamespace(modes={})
    runner._check_plan(settings, session, plan, 10, False)
    error = capsys.readouterr().err
    assert "joint_writers" in error and "reasoning_calibration" in error
    assert "SPARROW" not in error
    plan.plan_counts["joint"] = 1
    session.modes["alternate"] = {}
    runner._check_plan(settings, session, plan, 10, False)
    assert not capsys.readouterr().err


def test_packed_coverage_reports_active_and_preserved_schedules(capsys):
    settings = runner.Settings(joint_writers=False, reasoning_calibration=False)
    session = SimpleNamespace(projections=("nearest", "stochastic"))
    plan = SimpleNamespace(packed_coverage=2)
    runner._check_plan(settings, session, plan, 400, False)
    assert "Packed source comparisons | schedule 2" in capsys.readouterr().out
    for revision in (0, 1):
        plan.packed_coverage = revision
        runner._check_plan(settings, session, plan, 400, True)
        message = capsys.readouterr().err
        assert f"schedule {revision}" in message and "fresh work directory" in message
    runner._check_plan(settings, SimpleNamespace(), plan, 400, True)
    assert not capsys.readouterr().err
