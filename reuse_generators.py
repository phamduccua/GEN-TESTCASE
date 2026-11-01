"""Build k=2/3 suites from saved generators, without calling an LLM.

Keep existing inputs (including the larger small-scale families), generate only
missing inputs, and validate additions with the saved validator and oracle.
Generator failures, invalid inputs and duplicate outputs are recorded explicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from pipelines.analysis import answer_bound_violation
from pipelines.consensus import token_digest
from pipelines.dataset import load_problems_by_id
from pipelines.execution import run_oracle_batch
from pipelines.synthesis import (command_type, parse_commands, run_commands,
                                 with_seed_label)
from pipelines.validation import sanity_check, validate_inputs

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "eval"
VERSION = 1


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def build_theme(pid, theme, problem, validator, bounds):
    audits = sorted(theme.glob("*/_audit.json"))
    code = (theme / "_generator.cpp").read_text(encoding="utf-8")
    commands, errors = parse_commands((theme / "commands.txt").read_text(encoding="utf-8"))
    if errors:
        raise RuntimeError(f"{theme}: invalid saved commands: {errors}")
    signature = hashlib.sha256((str(VERSION) + code + json.dumps([
        (str(a.relative_to(theme)), a.read_text(encoding="utf-8"),
         [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
          for p in sorted(a.parent.glob("input_*.txt"))]) for a in audits
    ])).encode()).hexdigest()
    destinations = [EVAL / name / pid / theme.name for name in ("x2", "x3")]
    if all((d / "_reuse_theme.json").exists() and
           read(d / "_reuse_theme.json").get("signature") == signature for d in destinations):
        return

    families = []
    for a in audits:
        audit = read(a)
        inputs = [p.read_text(encoding="utf-8") for p in sorted(a.parent.glob("input_*.txt"))]
        small = audit.get("family_spec", {}).get("scale") == "small"
        # An empty, rejected family is not resurrected by this expansion.
        target = len(inputs) if small or not inputs else max(3, len(inputs))
        base = [c for c in commands if command_type(c) == audit["type"]]
        if target > len(inputs) and not base:
            raise RuntimeError(f"{a}: no saved commands for {audit['type']}")
        families.append(dict(name=a.parent.name, audit=audit, inputs=inputs,
                             target=target, base=base, added=[], rejected=[]))

    # Try saved parameter sets, then deterministic seed variants. A generator
    # with a singleton output may legitimately remain below k after deduplication.
    for rep in range(4):
        planned = [(f, with_seed_label(c, rep)) for f in families
                   if len(f["inputs"]) < f["target"] for c in f["base"]]
        if not planned:
            break
        error, outcomes = run_commands(code, [c for _, c in planned])
        if error:
            raise RuntimeError(f"{theme}: generator compilation failed: {error}")
        if len(outcomes) != len(planned):
            raise RuntimeError(f"{theme}: incomplete generator results")
        candidates = []
        for (f, c), outcome in zip(planned, outcomes):
            why = outcome.error if not outcome.ok else sanity_check(outcome.stdout)
            if why:
                f["rejected"].append({"args": c, "reason": why})
            elif outcome.stdout not in f["inputs"]:
                candidates.append((f, c, outcome.stdout))
        verdicts = validate_inputs(validator, [s for _, _, s in candidates])
        if len(verdicts) != len(candidates):
            raise RuntimeError(f"{theme}: incomplete validator results")
        valid = []
        for (f, c, s), (ok, why) in zip(candidates, verdicts):
            if ok:
                valid.append((f, c, s))
            else:
                f["rejected"].append({"args": c, "reason": why})
        results = run_oracle_batch(problem.oracle_code, problem.oracle_language_id,
                                   [s for _, _, s in valid]) if valid else []
        if len(results) != len(valid):
            raise RuntimeError(f"{theme}: incomplete oracle results")
        for (f, c, s), result in zip(valid, results):
            why = (answer_bound_violation(result.get("stdout", ""), bounds)
                   if result.get("ok") else result.get("status", "oracle failed"))
            if why:
                f["rejected"].append({"args": c, "reason": why})
            elif len(f["inputs"]) < f["target"] and s not in f["inputs"]:
                f["inputs"].append(s)
                f["added"].append({"args": c, "oracle_digest": token_digest(result["stdout"])})

    for k, dest in zip((2, 3), destinations):
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(theme / "_generator.cpp", dest / "_generator.cpp")
        shutil.copy2(theme / "commands.txt", dest / "commands.txt")
        for f in families:
            out = dest / f["name"]
            out.mkdir(parents=True, exist_ok=True)
            small = f["audit"].get("family_spec", {}).get("scale") == "small"
            selected = f["inputs"] if small else f["inputs"][:k]
            for old in out.glob("input_*.txt"):
                old.unlink()
            for i, s in enumerate(selected):
                (out / f"input_{i}.txt").write_text(s, encoding="utf-8", newline="")
            audit = dict(f["audit"])
            audit["reuse"] = {"source": str(theme / f["name"]), "k": k,
                              "n_tests": len(selected), "added": f["added"],
                              "rejected": f["rejected"],
                              "shortfall": max(0, k - len(selected)) if not small else 0}
            write(out / "_audit.json", audit)
        write(dest / "_reuse_theme.json", {"signature": signature, "no_llm": True})
    print(f"[{pid}/{theme.name}] k2={sum(min(2,len(f['inputs'])) if f['audit'].get('family_spec',{}).get('scale')!='small' else len(f['inputs']) for f in families)} "
          f"k3={sum(len(f['inputs']) for f in families)} "
          f"shortfall_families={sum(0 < len(f['inputs']) < f['target'] for f in families)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ids", default=(EVAL / "k23_ids.txt").read_text().strip())
    args = ap.parse_args()
    ids = args.ids.split(",")
    labels = {pid: read(EVAL / "pools" / f"{pid}.json")["oracle"]["label"] for pid in ids}
    problems, missing = load_problems_by_id(ROOT, ids, labels, with_submissions=False)
    if missing:
        raise RuntimeError(f"Missing dataset problems: {missing}")
    for problem in problems:
        pid = problem.id
        src = EVAL / "ours" / pid
        validator = (src / "_validator.cpp").read_text(encoding="utf-8")
        bounds = read(src / "constraints.json").get("answer_bounds") or []
        themes = sorted({a.parent.parent for a in src.glob("*/*/_audit.json")})
        if not themes:
            raise RuntimeError(f"{pid}: no saved generator families")
        for theme in themes:
            build_theme(pid, theme, problem, validator, bounds)
        for k in (2, 3):
            out = EVAL / f"x{k}" / pid
            for name in ("constraints.json", "capability.json", "_validator.cpp"):
                shutil.copy2(src / name, out / name)
            write(out / "_generation.json", {"id": pid, "status": "generated",
                  "source": str(src), "mode": "reuse_saved_generators", "no_llm": True,
                  "files_per_family": k,
                  "n_tests": len(list(out.glob("*/*/input_*.txt")))})
        print(f"[{pid}] DONE k=2,3 (saved generators, no LLM)", flush=True)


if __name__ == "__main__":
    main()
