"""Kiểm thử logic đồng thuận S+ và tách test mẫu — không cần Docker.

    python -m pytest tests -q
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipelines.consensus import (  # noqa: E402
    PASS, TLE, WA, RunResult, build_matrix, clean_positives, majority,
    paired_bootstrap, suite_metrics, token_digest,
)
from pipelines.samples import parse_samples  # noqa: E402


def ok(text: str) -> RunResult:
    return RunResult("Accepted", True, token_digest(text), None)


TLE_RUN = RunResult("Time Limit Exceeded", False)


def test_digest_ignores_whitespace_layout():
    assert token_digest("1 2\n3\n") == token_digest(" 1\t2 3")
    assert token_digest("1 2") != token_digest("12")


def test_majority_picks_largest_cluster_and_ignores_failed_runs():
    c = majority([ok("5"), ok("5"), ok("5"), ok("6"), TLE_RUN, TLE_RUN])
    assert c.valid and c.support == 3 and c.n_ok == 4          # 3/4 = 75% — vừa đủ
    assert c.expected.digest == token_digest("5")


def test_bare_majority_below_agreement_threshold_is_ambiguous():
    # 1011_C: 52% S+ một đáp án, 48% đáp án khác → test hỏng, không phải "đa số đúng"
    assert majority([ok("5"), ok("5"), ok("6")]).status == "no_majority"          # 67%
    assert majority([ok("5")] * 13 + [ok("6")] * 12).status == "no_majority"      # 52%
    assert majority([ok("5")] * 9 + [ok("6")] * 3).valid                          # 75%


def test_tie_or_single_vote_is_not_a_majority():
    assert majority([ok("1"), ok("2")]).status == "no_majority"
    assert majority([ok("1"), TLE_RUN]).status == "no_majority"      # 1 phiếu < min_support
    assert majority([TLE_RUN]).status == "no_valid"


def test_float_kind_compares_with_eps():
    a = RunResult("Accepted", True, "x", "0.3333333")
    b = RunResult("Accepted", True, "y", "0.3333334")
    c = majority([a, b], kind="float", eps=1e-6)
    assert c.valid and c.support == 2


def matrix(suite, per_label):
    tests = [f"t{j}" for j in range(len(next(iter(per_label.values()))))]
    return build_matrix(suite, tests, per_label, positives={l for l in per_label if l.startswith("p")})


def test_matrix_cells_and_invalid_tests():
    m = matrix("x", {
        "p1": [ok("1"), ok("a")],
        "p2": [ok("1"), ok("b")],          # test 1: ba S+ ba đáp án → không hợp lệ
        "p3": [TLE_RUN, ok("c")],
        "n1": [ok("2"), ok("z")],
    })
    assert m.valid_idx == [0]
    assert m.rows["p1"] == PASS + "-"
    assert m.rows["p3"] == TLE + "-"
    assert m.rows["n1"] == WA + "-"
    met = suite_metrics(m, ["p1", "p2", "p3"], ["n1"])
    assert met["TP"] == 2 and met["TPR"] == 2 / 3 and met["TNR"] == 1.0
    assert met["invalid_test_rate"] == 0.5


def test_clean_positives_uses_reference_only():
    ref = matrix("ref", {"p1": [ok("1")], "p2": [ok("1")], "p4": [ok("1")], "p3": [ok("9")]})
    kept, removed = clean_positives(["p1", "p2", "p4", "p3"], [ref])            # 3/4 đồng ý
    assert kept == ["p1", "p2", "p4"] and removed["p3"].startswith("ref:t0:W")
    # Không có bộ tham chiếu → không loại ai (chế độ 'samples' sau cổng test mẫu).
    assert clean_positives(["p1", "p3"], [])[0] == ["p1", "p3"]


def test_known_answers_override_vote():
    m = build_matrix("samples", ["s0"], {"p1": [ok("7")], "p2": [ok("7")], "p3": [ok("8")]},
                     positives={"p1", "p2", "p3"}, answers=["8\n"])
    assert m.rows == {"p1": WA, "p2": WA, "p3": PASS}


def test_paired_bootstrap_detects_consistent_gain():
    d = paired_bootstrap([0.9] * 50, [0.8] * 50, iters=500)
    assert abs(d["mean_diff"] - 0.1) < 1e-9 and d["p_two_sided"] == 0.0


def test_parse_samples_multiple_pairs_and_note():
    desc = ("Statement.\n\nExamples\n\nInput\n\n5 4\n2 1\n\n\nOutput\n\n1\n\n\n"
            "Input\n\n3\n\n\nOutput\n\n0\n\nNote\n\nInput here is not a sample.")
    assert parse_samples(desc) == [("5 4\n2 1\n", "1\n"), ("3\n", "0\n")]
    assert parse_samples("no samples here") == []


def test_runtime_error_is_not_classified_as_tle():
    from pipelines.consensus import RE, status_code
    assert status_code("Runtime Error (NZEC)") == RE
    assert status_code("Time Limit Exceeded") == TLE


def test_hardtests_payload_decodes_without_pickle_loads():
    import base64, pickle, zlib, pytest
    from fetch_baselines import case_inputs, decode_hardtests
    import json
    js = json.dumps([{"input": "3\n1 1 1", "output": "1"}, ["2\n5 5", "5"]])
    for proto in (2, 4, 5):
        payload = base64.b64encode(zlib.compress(pickle.dumps(js, protocol=proto))).decode()
        assert case_inputs(payload, True) == ["3\n1 1 1", "2\n5 5"]
    evil = base64.b64encode(zlib.compress(pickle.dumps(["not", "a str"]))).decode()
    with pytest.raises(ValueError):
        decode_hardtests(evil)


def test_llm_infra_failures_are_counted_per_problem(tmp_path):
    from pipelines import llm

    class AuthenticationError(Exception):
        status_code = 401

    llm.set_usage_log(tmp_path / "u.jsonl")
    llm._note_failure(ValueError("bad json"))            # lỗi nội dung — không phải hạ tầng
    assert llm.infra_failures() == []
    llm._note_failure(AuthenticationError("token expired"))
    assert len(llm.infra_failures()) == 1
    llm.set_usage_log(tmp_path / "v.jsonl")               # bài mới → đếm lại từ đầu
    assert llm.infra_failures() == []
    llm.set_usage_log(None)


def test_parse_json_tolerates_endpoint_wrappers():
    from pipelines.llm import clean_content, parse_json
    assert parse_json('<escape>{"a": 1, "b": [2,3]}</escape>') == {"a": 1, "b": [2, 3]}
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Here it is: {"a": 1} thanks') == {"a": 1}
    assert clean_content("<escape>plain text</escape>") == "plain text"
    assert clean_content("no wrapper") == "no wrapper"


def test_parse_samples_unescapes_html_entities():
    desc = "Examples\n\nInput\n\n1\n&lt;&gt;\n\nOutput\n\n0\n"
    assert parse_samples(desc) == [("1\n<>\n", "0\n")]


def test_hardtests_streaming_decoder_handles_large_payloads():
    import base64, json, pickle, zlib
    from fetch_baselines import iter_hardtests_inputs
    cases = [{"input": f"{i}\n" + "x" * (3_000_000 if i == 3 else 10), "output": "o" * 1000}
             for i in range(20)]
    payload = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(cases), protocol=4))).decode()
    got = list(iter_hardtests_inputs(payload))
    assert got == [c["input"] for c in cases]
    assert list(iter_hardtests_inputs(json.dumps(cases[:2]))) == [cases[0]["input"], cases[1]["input"]]


def test_iter_arrow_inputs_reads_strings_one_by_one():
    import pyarrow as pa
    from fetch_baselines import iter_arrow_inputs
    arr = pa.array([[{"input": "1\n"}, {"input": None}, {"input": "2\n"}]],
                   type=pa.list_(pa.struct([("input", pa.string())])))
    assert list(iter_arrow_inputs(arr[0])) == ["1\n", "2\n"]
    assert list(iter_arrow_inputs(pa.array([["a", "b"]])[0])) == ["a", "b"]


def test_hourly_quota_has_bounded_backoff(monkeypatch):
    from dataclasses import replace
    import pytest
    from pipelines import llm

    class RateLimitError(Exception):
        status_code = 429

    calls, sleeps = [], []
    monkeypatch.setattr(llm, "CONFIG", replace(llm.CONFIG, max_attempts=4))
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    monkeypatch.setattr(llm.random, "uniform", lambda *args: 0)

    def call():
        calls.append(1)
        if len(calls) < 4:
            raise RateLimitError("limit of messages per hour")
        return "ok"

    assert llm._with_retry(call) == "ok"
    assert sleeps == [1, 2, 4]
    calls.clear()
    sleeps.clear()

    def exhausted():
        calls.append(1)
        raise RateLimitError("limit of messages per hour")

    with pytest.raises(RateLimitError):
        llm._with_retry(exhausted)
    assert len(calls) == 4
    assert sleeps == [1, 2, 4]


def test_family_tests_store_inputs_and_oracle_digest_only(tmp_path):
    import json
    from pipelines.consensus import token_digest
    from pipelines.synthesis import save_family_tests
    save_family_tests(tmp_path, {"name": "f"}, "t1", [["1"]], ["1 2\n", "3\n"], ["3\n", "3\n"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["_audit.json", "input_0.txt", "input_1.txt"]
    audit = json.loads((tmp_path / "_audit.json").read_text(encoding="utf-8"))
    assert audit["oracle_outputs"][0] == {"digest": token_digest("3"), "bytes": 2}


def test_long_oracle_output_is_hashed_in_summary():
    from main import _short_output, ORACLE_OUTPUT_KEEP
    from pipelines.output_analysis import check_target_matches
    assert _short_output("42\n") == "42\n"
    big = _short_output("1 " * ORACLE_OUTPUT_KEEP)
    assert big.startswith("<") and "sha256:" in big
    assert check_target_matches([{"target_answer": "1", "oracle_output": big}]) == []
