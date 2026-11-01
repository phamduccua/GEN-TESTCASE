"""Cross-platform entry point. Run `python manage.py --help`."""

import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
SCRIPTS = {
    "experiment": "run_experiment.py",
    "generate": "run_benchmark.py",
    "select": "select_problems.py",
    "pools": "build_pools.py",
    "samples": "prepare_suites.py",
    "fetch": "fetch_baselines.py",
    "evaluate": "run_consensus_eval.py",
    "prune": "prune_suite.py",
}


def run(command):
    subprocess.run([str(x) for x in command], cwd=ROOT, check=True)


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", help="LLM profile from config/llm.toml")
    parser.add_argument("command", choices=["setup", "doctor", "llm-check", "judge-up",
                                           "judge-stop", "test", *SCRIPTS])
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments forwarded to script")
    options = parser.parse_args()
    args = options.args
    if args[:1] == ["--"]:
        args = args[1:]
    if options.command == "setup":
        if args not in ([], ["--dev"]):
            parser.error("setup accepts only --dev")
        target = ROOT / ".venv"
        if not target.exists():
            venv.EnvBuilder(with_pip=True).create(target)
        python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        run([python, "-m", "pip", "install", "-r",
             "requirements-dev.txt" if args else "requirements.txt"])
        if not (ROOT / ".env").exists():
            (ROOT / ".env").write_bytes((ROOT / ".env.example").read_bytes())
        print("Setup complete. Configure .env, then run doctor and llm-check.")
        return
    if options.profile:
        os.environ["LLM_PROFILE"] = options.profile
    if options.command == "test":
        run([sys.executable, "-m", "pytest", "tests", *args])
        return
    if options.command == "doctor":
        missing = [name for name in ("dotenv", "openai", "datasets", "pyarrow", "openpyxl")
                   if importlib.util.find_spec(name) is None]
        print(f"Python: {sys.version.split()[0]}; OS: {sys.platform}; repo: {ROOT}")
        if missing:
            raise RuntimeError(f"Missing dependencies: {', '.join(missing)}; run setup")
    from pipelines.config import load_llm_config
    config = load_llm_config()
    os.environ["PYTHONIOENCODING"] = "utf-8"
    if options.command in SCRIPTS:
        run([sys.executable, "-u", SCRIPTS[options.command], *args])
    elif options.command == "llm-check":
        from pipelines.llm import chat_text, chat_json
        from openai import OpenAIError
        try:
            print(chat_text("Reply with OK.", temperature=0))
            result = chat_json('Return a JSON object with key "ok" and boolean value true.', temperature=0)
        except OpenAIError as exc:
            raise RuntimeError(f"LLM check failed ({type(exc).__name__}): {exc}") from exc
        if not isinstance(result, dict) or result.get("ok") is not True:
            raise RuntimeError(f"Unexpected JSON response: {result!r}")
        print("Text and JSON requests succeeded.")
    elif options.command == "doctor":
        from local_judge import container_ready
        from urllib.parse import urlsplit
        endpoint = urlsplit(config.base_url)
        print(f"LLM: {config.model}; host: {endpoint.hostname}; JSON mode: {config.json_mode}")
        print(f"Dataset: {len(list(ROOT.glob('data*.arrow')))} Arrow shards")
        ok, message = container_ready()
        print(f"Judge: {message}")
        if not ok:
            raise RuntimeError("Judge unavailable; start Docker and run judge-up")
    elif options.command == "judge-up":
        from local_judge import CONTAINER, mount_flags
        run(["docker", "build", "-t", "tcgen-judge", ROOT / "docker"])
        existing = subprocess.run(["docker", "container", "inspect", CONTAINER],
                                  capture_output=True, check=False)
        if existing.returncode == 0:
            run(["docker", "start", CONTAINER])
        else:
            run(["docker", "run", "-d", "--name", CONTAINER, "--network", "none",
                 "--memory", "4g", "--restart", "unless-stopped", *mount_flags(), "tcgen-judge"])
        run([sys.executable, "local_judge.py", "--selftest"])
    elif options.command == "judge-stop":
        from local_judge import CONTAINER
        run(["docker", "stop", CONTAINER])


if __name__ == "__main__":
    if sys.version_info < (3, 11):
        sys.exit("Python 3.11+ is required.")
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        sys.exit(f"Error: {exc}")
