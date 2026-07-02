from algorithms.baseline.drl.evaluate import (
    extract_episode_success,
    extract_episode_success_with_source,
)


def test_extract_episode_success_prefers_termination_info():
    info = {
        "termination": {"success": True},
        "episode_summary": {"success": False},
        "episode": {"success": False},
    }

    assert extract_episode_success(info) is True


def test_extract_episode_success_reads_episode_summary():
    info = {
        "episode_summary": {"success": True},
        "episode": {"success": False},
    }

    assert extract_episode_success(info) is True


def test_extract_episode_success_keeps_monitor_fallback():
    info = {"episode": {"success": True}}

    assert extract_episode_success(info) is True


def test_extract_episode_success_reports_source():
    info = {
        "termination": {"success": False},
        "episode_summary": {"success": True},
    }

    success, source = extract_episode_success_with_source(info)

    assert success is False
    assert source == "termination.success"
