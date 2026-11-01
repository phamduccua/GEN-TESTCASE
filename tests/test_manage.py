"""Launch from another directory without relying on platform-specific shells."""

from pathlib import Path
import subprocess
import sys

import manage


def test_help_works_outside_repo(tmp_path):
    result = subprocess.run([sys.executable, str(Path(manage.__file__)), "--help"],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0
    assert "judge-up" in result.stdout and "--profile" in result.stdout


def test_forwarded_arguments_and_profile(monkeypatch):
    commands = []
    monkeypatch.setattr(sys, "argv", ["manage.py", "--profile", "ollama", "generate",
                                      "--", "--limit", "1", "--out", "eval/test run"])
    monkeypatch.setattr(manage, "run", commands.append)
    monkeypatch.setenv("LLM_PROFILE", "local")
    manage.main()
    import os
    assert os.environ["LLM_PROFILE"] == "ollama"
    assert commands == [[sys.executable, "-u", "run_benchmark.py", "--limit", "1",
                         "--out", "eval/test run"]]
