from algorithms.baseline.drl.evaluate import extract_episode_success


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
