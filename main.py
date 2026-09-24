"""
Hệ thống tổng hợp bộ chấm cho Lập trình Thi đấu (Competitive Programming Judge Synthesis System)
Điểm vào chính của chương trình.

Cách sử dụng (chỉnh sửa trực tiếp khối __main__ bên dưới):
  python main.py

Sử dụng theo chương trình (Programmatic):
  from main import generate_judge
  summary = generate_judge(problem, oracle_code, language_id)
"""

import json
import re
from pathlib import Path

from pipelines.analysis          import analyze_capability, extract_constraints, save_capability
from pipelines.planning          import plan_tests, save_plan, flatten_families, compile_dsl
from pipelines.hidden_planner     import plan_hidden_patterns
from pipelines.synthesis         import synthesize_family, run_generator, save_synthesis_multi
from pipelines.validation        import sanity_check, normalize_input, validate_input
from pipelines.validator_builder import build_validator
from pipelines.execution         import run_oracle, LANG
from pipelines.evaluation        import evaluate_testcase_multi, save_evaluation
from pipelines.output_analysis   import (
    output_distribution, detect_trivial_vulnerability,
    check_target_matches, summarize_trivial_killing,
)
from pipelines.diversity         import (
    size_profile, input_diversity, diversity_profile, subcase_shortfall,
    static_randomness, variation_allowed, intra_case_diversity,
    indexes_by_test_index,
)
from pipelines.taxonomy          import is_single_instance, has_uniform_values

# --------------------------------------------------------------------------- #
# Các hàm hỗ trợ
# --------------------------------------------------------------------------- #

def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_")[:40] or "family"

def name_of(family: dict) -> str:
    return family.get("name", "unnamed")

def entry_quality(entry: dict, trivial_labels: list[str]) -> tuple:
    """
    Khoá xếp hạng để so hai lần sinh của cùng một họ kiểm thử. Lớn hơn là tốt hơn.

    Ưu tiên theo thứ tự: giết được nhiều lời giải sai thật hơn → không bị suy
    biến (các tệp không giống hệt nhau) → đầu vào lớn hơn.
    """
    return (
        real_kill_count(entry, trivial_labels),
        0 if (entry.get("input_diversity") or {}).get("degenerate") else 1,
        entry.get("input_bytes", 0),
    )


def killed_labels(entry: dict) -> list[str]:
    return (entry.get("metrics") or {}).get("killed") or []


def real_kill_count(entry: dict, trivial_labels: list[str]) -> int:
    """
    Số lời giải sai THẬT bị họ kiểm thử này loại, không tính trivial solver.

    Các bộ giải in hằng số được tiêm vào pool để đo rủi ro dương tính giả, nhưng
    chúng bị giết bởi hầu như mọi bộ test hợp lệ. Gộp chúng vào kill_rate làm chỉ
    số này gần như không bao giờ chạm 0, che mất đúng những family cần sinh lại.
    """
    killed = (entry.get("metrics") or {}).get("killed") or []
    return sum(1 for label in killed if label not in trivial_labels)

def _log(verbose: bool, *args):
    if verbose:
        print(*args, flush=True)

def build_trivial_solvers(capability: dict) -> list[dict]:
    """
    Xây dựng các bộ giải Python luôn in ra một đáp án được mã hóa cứng.
    Một bộ kiểm thử tốt phải LOẠI tất cả chúng (loại = có ít nhất một trường hợp kiểm thử tạo ra đầu ra sai).
    Được xây dựng từ answer_space.trivial_outputs trong quá trình phân tích năng lực (capability analysis).
    """
    trivial_outputs = capability.get("answer_space", {}).get("trivial_outputs", [])
    py_id = LANG.get("python", 71)
    solvers = []
    for val in trivial_outputs:
        code = (
            "import sys\n"
            "lines=[l.strip() for l in sys.stdin.read().splitlines() if l.strip()]\n"
            "t=int(lines[0]) if lines else 1\n"
            f"print('\\n'.join(['{val}']*t))\n"
        )
        solvers.append({
            "code": code,
            "language_id": py_id,
            "label": f"trivial_print_{val}",
        })
    return solvers

# --------------------------------------------------------------------------- #
# Phần lõi: xử lý một họ trường hợp kiểm thử
# --------------------------------------------------------------------------- #

def _timeout_for(family: dict) -> int:
    """
    Timeout của bộ sinh theo QUY MÔ đầu vào (`scale`), không theo nhãn loại.

    Đo được trước khi bỏ ba nhãn cũ: family `negative` lớn nhất sinh ra 18 MB
    còn family `performance` nhỏ nhất chỉ 177 KB — nhãn loại không dự báo được
    thời gian sinh, nên family suy biến-ở-quy-mô hay bị timeout oan.
    """
    from pipelines.synthesis import GENERATOR_TIMEOUT_PERF, GENERATOR_TIMEOUT_DEFAULT
    large = (
        family.get("scale") == "max"
        or str(family.get("boundary_position", "")).lower() in ("max", "degenerate")
        or bool((family.get("constraints") or {}).get("target_size"))
    )
    return GENERATOR_TIMEOUT_PERF if large else GENERATOR_TIMEOUT_DEFAULT


# Số lần một lỗi ĐỒNG DẠNG được phép lặp lại trước khi bỏ cuộc. Khi generator
# trượt cùng một ràng buộc nhiều lần liên tiếp, gần như chắc chắn đặc tả họ kiểm
# thử mâu thuẫn với validator (ví dụ: kế hoạch đòi "điểm trùng nhau" trong khi đề
# bảo đảm mọi điểm phân biệt) — sửa mã nguồn không bao giờ cứu được, và mỗi lần
# thử lại tốn một lời gọi LLM.
STUCK_THRESHOLD = 5

# Số lần ép bộ sinh tuân thủ spec (ngẫu nhiên hoá + đủ sub-testcase) trước khi
# đành chấp nhận một họ kém chất lượng — còn hơn mất hẳn họ đó.
MAX_SPEC_REPAIRS = 2

# Số tệp tối thiểu cho family `scale == "small"` (xem _process_family).
SMALL_SCALE_FILES = 8


def _is_python_traceback(message: str) -> bool:
    return "Traceback" in message or "exited with code" in message


def _is_validator_failure(message: str) -> bool:
    """
    Đây có phải VALIDATOR TỪ CHỐI đầu vào không?

    Nhận diện bằng dấu hiệu tường minh do validation.validate_input phát ra, chứ
    KHÔNG suy ra bằng "không phải traceback": bản thân validator cũng có thể crash
    và khi đó thông báo cũng chứa traceback, dễ bị xếp nhầm loại.
    """
    return "VALIDATOR FAILED" in (message or "")


def _error_headline(message: str) -> str:
    """
    Rút phần CÓ THÔNG TIN của thông báo lỗi để in ra log.

    Với traceback Python, 120 ký tự ĐẦU chỉ là khung ("Generator exited with
    code ...: Traceback (most recent call last):") — giống hệt nhau ở mọi lỗi, nên
    log trông như lặp một lỗi duy nhất trong khi thực ra mỗi lượt hỏng một kiểu.
    Thứ cần đọc là DÒNG CUỐI (kiểu exception + thông điệp) kèm số dòng gây lỗi.
    """
    msg = (message or "").strip()
    if not _is_python_traceback(msg):
        return msg[:150].replace("\n", " ")

    lines = [l.strip() for l in msg.splitlines() if l.strip()]
    tail = lines[-1] if lines else msg
    nos = re.findall(r"line (\d+)", msg)
    where = f"(dòng {nos[-1]}) " if nos else ""
    return f"{where}{tail[:150]}"


def _error_signature(message: str) -> str:
    """
    Rút gọn thông báo lỗi thành 'loại lỗi', bỏ qua số liệu cụ thể.

    HAI loại lỗi cần đối xử NGƯỢC nhau:

    * Validator FAIL — "Duplicate power source (0,0) at line 3" và cùng lỗi ở
      line 4 là CÙNG một lỗi; số dòng chỉ là chi tiết, phải bỏ để nhận ra generator
      đang đâm vào đúng một ràng buộc đề cấm.

    * Generator crash (Traceback Python) — NGƯỢC lại: số dòng chính là danh tính.
      Crash ở dòng 4 rồi crash ở dòng 7 nghĩa là mô hình đã sửa code và gặp bug
      MỚI — đang tiến triển, không hề kẹt. Nghiền mất số dòng (như bản cũ) khiến
      hai crash khác nhau bị gộp thành một, và pipeline bỏ cuộc oan ở lần thứ 5.
      Nên ở đây GIỮ số dòng cuối + kiểu exception.
    """
    if _is_python_traceback(message):
        line_nos = re.findall(r"line (\d+)", message)
        last_line = line_nos[-1] if line_nos else "?"
        # dòng cuối của traceback thường là "TypeError: ..." / "ValueError: ..."
        tail = [l.strip() for l in message.strip().splitlines() if l.strip()]
        exc = re.sub(r"[0-9]+", "N", tail[-1].lower())[:50] if tail else ""
        return f"pytb line {last_line} {exc}"[:80]

    body = message.split("FAIL:", 1)[-1]
    return re.sub(r"[^a-z]+", " ", body.lower()).strip()[:80]


def _process_family(
        family: dict,
        idx: int,
        problem_statement: str,
        oracle_code: str,
        language_id: int,
        oracle_lang: str,
        cat_dir: Path,
        solver_pool: list[dict],
        capability: dict,
        validator_code: str,
        verbose: bool,
        feedback: str = "",
        files_per_family: int = 2,
) -> dict | None:
    """
    PROMPT3 → bộ sinh → kiểm tra tính hợp lệ cơ bản → bộ kiểm định → oracle → [đánh giá] → lưu.
    Trả về mục tóm tắt hoặc None nếu thất bại.
    """
    name = family.get("name", f"family_{idx}")
    label = family.get("taxonomy_key") or family.get("theme", "freeform")
    _log(verbose, f"  [{family.get('priority', '?'):6}/{family.get('scale', '?'):3}] {label}")

    # Biên dịch DSL: chèn các ràng buộc năng lực vào đặc tả họ trường hợp kiểm thử
    compiled_family = compile_dsl(family, capability)

    # Trường hợp mà không gian đầu vào hợp lệ chỉ là MỘT điểm ("mọi giá trị ở cực
    # đại", "lưới 1×1", "xâu rỗng"). Ép sinh lại để có K tệp khác nhau là đòi hỏi
    # điều bất khả thi: chúng phải trùng nhau. Chỉ khử trùng lặp và đi tiếp.
    single_instance = is_single_instance(family.get("taxonomy_key", ""))
    if single_instance:
        _log(verbose, "    [một-instance] bỏ qua cổng ngẫu nhiên hoá — "
                      "không gian đầu vào chỉ có một điểm, chỉ khử trùng lặp")

    # Case mà giá trị giống nhau TRONG một tệp chính là yêu cầu ("mọi phần tử
    # bằng nhau", "trọng số bằng nhau", "nhiều bản trùng lặp"). Cổng đa dạng nội
    # tệp sẽ phạt đúng những family đang làm đúng. Các TỆP vẫn phải khác nhau —
    # giá trị được lặp phải là một giá trị ngẫu nhiên khác nhau mỗi lần chạy.
    uniform_values = has_uniform_values(family.get("taxonomy_key", ""))
    if uniform_values:
        _log(verbose, "    [giá-trị-đồng-nhất] bỏ qua cổng đa dạng NỘI TỆP — "
                      "case này yêu cầu các giá trị giống nhau; các tệp vẫn phải khác nhau")

    # `feedback` đến từ vòng phản hồi kill-rate: họ kiểm thử này đã được sinh một
    # lần và không giết được lời giải sai nào, nên lần này phải làm khó hơn.
    error_context = feedback
    error_history: list[str] = []          # các lỗi ĐÃ gặp, để LLM không lặp lại
    # HAI bộ đếm tách bạch, vì hai loại lỗi có ý nghĩa khác hẳn nhau:
    #   signature_count  — số lần VALIDATOR TỪ CHỐI cùng một lỗi. Chỉ bộ đếm này
    #                      mới đẩy tới ngưỡng bỏ cuộc: validator từ chối lặp lại
    #                      nghĩa là kế hoạch đòi đầu vào đề CẤM, sửa nữa vô ích.
    #   generator_crashes — số lần MÃ BỘ SINH tự chết (traceback). Đây là bug code
    #                      mô hình sửa được, nên chỉ ghi nhận để theo dõi chứ
    #                      không bao giờ làm bỏ cuộc sớm.
    signature_count: dict[str, int] = {}
    generator_crashes = 0
    spec_repairs = 0
    diversity: dict = {}
    shortfall: dict | None = None
    static: dict = {}
    intra: dict = {}
    max_repair = 10
    # Số tệp sinh cho mỗi họ kiểm thử. Đây là núm điều khiển chi phí lớn nhất
    # của toàn pipeline: mỗi tệp tốn 1 lời gọi oracle + 1 lời gọi cho MỖI bộ giải
    # trong pool đánh giá. Với K=2 và pool 10 là 22 lời gọi judge cho một family.
    #
    # K=2 là đủ để mọi cổng đa dạng vẫn hoạt động: so hai tệp với nhau vẫn phát
    # hiện được generator hardcode, chỉ hoán vị, hay bỏ qua TEST_INDEX. Tăng K
    # chỉ làm dày thêm cùng một tính chất chứ không mở ra tính chất mới — thứ
    # quyết định là chất lượng từng tệp, không phải số lượng tệp.
    K = max(1, files_per_family)
    # Family `small` rẻ cả lúc sinh lẫn lúc chấm (vài byte mỗi tệp), và giá trị
    # của nó nằm ở việc phủ NHIỀU cấu trúc nhỏ khác nhau — một tệp không đủ.
    if family.get("scale") == "small":
        K = max(K, SMALL_SCALE_FILES)

    for attempt in range(max_repair + 1):
        spec = dict(compiled_family)
        if error_context:
            # Đưa cả lịch sử chứ không chỉ lỗi cuối: chỉ thấy lỗi cuối thì mô hình
            # không biết mình đã thử cách đó và trượt rồi, nên nó sinh lại y hệt.
            spec["_previous_error"] = error_context
            if len(error_history) > 1:
                spec["_previous_error"] += (
                    "\n\nEARLIER attempts also failed, for these reasons:\n"
                    + "\n".join(f"  - {e}" for e in error_history[:-1][-4:])
                    + "\nDo NOT repeat any of the approaches that already failed above."
                )

        # PROMPT3 — tổng hợp bộ sinh và bộ kiểm định
        try:
            gen_result = synthesize_family(problem_statement, spec, oracle_code, oracle_lang)
        except Exception as e:
            _log(verbose, f"    [prompt3 error] {e}")
            return None

        gen_code = gen_result.get("generator_code", "")
        if not gen_code.strip():
            _log(verbose, "    [skip] no generator_code")
            return None

        # Kiểm tra TĨNH trước khi chạy: bộ sinh có khả năng tạo đầu ra khác nhau
        # không? Bắt được ngay kiểu `random.seed(...)` rồi hardcode toàn bộ dữ
        # liệu, mà không phải tốn 5 lần chạy generator + 5 lần validator mới biết.
        # TEST_INDEX dùng làm chỉ số mảng: các tệp vẫn khác nhau hợp lệ nên mọi
        # cổng đa dạng đều cho qua, nhưng chỉ K phần tử đầu của mảng từng được
        # dùng. Cổng này là LƯỚI DỰ PHÒNG: gốc rễ đã sửa bằng cách đưa
        # `size_range` (một khoảng) thay cho `size_sweep` (một mảng) — không
        # có mảng thì không có gì để lập chỉ số. Nhưng mô hình vẫn có thể tự
        # dựng mảng, nên vẫn chặn.
        indexing = indexes_by_test_index(gen_code)
        if indexing["indexes"] and spec_repairs < MAX_SPEC_REPAIRS:
            spec_repairs += 1
            error_context = (
                f"TEST_INDEX USED AS AN ARRAY SUBSCRIPT — {indexing['reason']}.\n"
                f"This generator runs only {K} times, so only the first {K} entries "
                f"of that list are ever produced. Every larger entry, including the "
                f"maximum size, is dead code and the size sweep is defeated. The "
                f"files still differ, so no diversity check catches this.\n"
                f"TEST_INDEX is for SEEDING ONLY. Draw the size at random instead:\n"
                f"  random.seed(int(os.environ.get('TEST_INDEX', 0)))\n"
                f"  n = random.choice(size_sweep)        # or\n"
                f"  n = random.randint(min_n, max_n)\n"
                f"Never write `sizes[test_index]` or any subscript whose index "
                f"derives from TEST_INDEX."
            )
            _log(verbose, f"    [spec {spec_repairs}/{MAX_SPEC_REPAIRS}] {indexing['reason']}")
            continue

        static = static_randomness(gen_code)
        if static["deterministic"] and not single_instance \
                and variation_allowed(compiled_family)[0] \
                and spec_repairs < MAX_SPEC_REPAIRS:
            spec_repairs += 1
            _, why = variation_allowed(compiled_family)
            error_context = (
                f"DETERMINISTIC GENERATOR — {static['reason']}.\n"
                f"It produces {K} byte-identical files, while {why}.\n"
                f"Calling random.seed() while every printed value is a literal in "
                f"your source is worthless.\n\n"
                f"Your problem is not 'forgot to call random'. It is that you do "
                f"not yet know how to randomize WHILE PRESERVING the structural "
                f"property this family targets. Follow these 4 steps exactly:\n"
                f"  1. Draw the SHAPE PARAMETERS at random (size, scale, offset, "
                f"counts).\n"
                f"  2. BUILD the structure from those parameters — no literals.\n"
                f"  3. Apply a randomly chosen INVARIANT-PRESERVING TRANSFORM: "
                f"geometry -> translate by (dx, dy) / scale by k / reflect an axis; "
                f"arrays -> add a constant / permute; graphs -> relabel vertices by "
                f"a random permutation / shuffle the edge list.\n"
                f"  4. SHUFFLE the emission order of anything the problem treats "
                f"as a set.\n\n"
                f"Example: instead of `pts = [(0,0), (0,2), (2,0)]`, write\n"
                f"  s = random.randint(1, 10**5); dx = random.randint(-10**8, 10**8)\n"
                f"  pts = [(0,0), (0,2*s), (2*s,0)]\n"
                f"  pts = [(x+dx, y) for x, y in pts]; random.shuffle(pts)\n"
                f"The point count and the triangular shape stay fixed; position, "
                f"scale and ordering all change.\n"
                f"If the spec pins an exact boundary (e.g. N=N_max), keep THAT "
                f"value fixed and randomize everything else."
            )
            _log(verbose, f"    [spec {spec_repairs}/{MAX_SPEC_REPAIRS}] tĩnh: {static['reason']}")
            continue

        # Thực thi bộ sinh K lần
        generated_inputs = []
        try:
            for k in range(K):
                # Cận được TRUYỀN VÀO lúc chạy, không nhúng vào mã nguồn. Khai
                # báo `N_MIN, N_MAX = 3, 100000` ở đầu file vẫn là số cứng, chỉ
                # là dời chỗ: nếu ràng buộc đọc sai thì không gì phát hiện được.
                # Truyền qua môi trường thì cận luôn khớp với constraints.json.
                raw = run_generator(
                    gen_code, timeout=_timeout_for(family),
                    env={
                        "TEST_INDEX": str(k),
                        "BOUNDS": json.dumps(
                            (compiled_family.get("constraints") or {}).get("var_bounds") or {}),
                        "SIZE_RANGE": json.dumps(
                            (compiled_family.get("constraints") or {}).get("size_range") or {}),
                    })
                sanity_check(raw)
                full_input = normalize_input(raw)
                if validator_code.strip():
                    validate_input(validator_code, full_input)
                generated_inputs.append(full_input)

            # Validator chỉ kiểm tra đầu vào HỢP LỆ, không kiểm tra generator có
            # làm đúng việc được giao. Hai cách bỏ bê spec phổ biến nhất, cả hai
            # đều lọt qua validator:
            #   1. phớt lờ TEST_INDEX  → K tệp giống hệt nhau, trả tiền chấm K lần
            #                            cho đúng MỘT test;
            #   2. phớt lờ min_subcases → in T=1 trong khi spec đòi >= 15.
            multi_test = capability.get("multi_test_case", False)
            diversity = input_diversity(generated_inputs, compiled_family)
            shortfall = subcase_shortfall(generated_inputs, compiled_family, multi_test)
            # Đa dạng NỘI TỆP: 5 tệp khác nhau vẫn có thể mỗi tệp là T bản sao của
            # cùng một sub-case. Chỉ xét phía dữ liệu vào ở đây; phía đáp án tính
            # lại sau khi chạy oracle và chỉ dùng để báo cáo.
            intra = intra_case_diversity(generated_inputs, [], multi_test)

            # `intra["degenerate"]` chỉ tính khi case KHÔNG đòi hỏi giá trị đồng nhất.
            intra_bad = intra["degenerate"] and not uniform_values
            if (not single_instance
                    and (diversity["degenerate"] or diversity.get("cosmetic")
                         or shortfall or intra_bad)
                    and spec_repairs < MAX_SPEC_REPAIRS):
                spec_repairs += 1
                parts = []
                if diversity["degenerate"]:
                    parts.append(
                        f"GENERATOR IS NOT RANDOM: {diversity['reason']}.\n"
                        f"This generator is executed {K} times with the environment "
                        f"variable TEST_INDEX = 0..{K - 1}, and it MUST emit a "
                        f"different file each time. Read os.environ['TEST_INDEX'], "
                        f"use it to seed random, then actually RANDOMIZE the data: "
                        f"element values, ordering, and sizes within the legal "
                        f"range. Computing a seed and never drawing from it is "
                        f"worthless. Preserve the structural property this family "
                        f"targets — vary only the concrete data."
                    )
                if diversity.get("cosmetic"):
                    parts.append(
                        f"COSMETIC RANDOMISATION: {diversity['reason']}.\n"
                        f"Shuffling the emission order is NOT randomisation when the "
                        f"problem treats the data as a set — all {K} files are "
                        f"permutations of ONE dataset and the oracle returns the same "
                        f"answer for every one of them, so you produced a single test "
                        f"{K} times.\n"
                        f"The VALUES themselves must be drawn at random, not computed "
                        f"by a deterministic formula. If the family pins the size "
                        f"(a minimum-size case), then the size is the ONLY thing that "
                        f"stays fixed — every coordinate, weight and label must still "
                        f"vary between runs, along with the shape parameters "
                        f"(a collinear line's slope and intercept, the spacing between "
                        f"points, the offset of the whole configuration)."
                    )
                if intra_bad:
                    parts.append(
                        f"SUB-TESTCASES INSIDE ONE FILE ARE IDENTICAL: "
                        f"{intra['reason']}.\n"
                        f"Each file holds several sub-testcases and they must "
                        f"DIFFER: different sizes, different data, leading to "
                        f"different answers. Repeating one sub-testcase T times "
                        f"means the file really exercises a single situation."
                    )
                if shortfall:
                    parts.append(
                        f"TOO FEW SUB-TESTCASES: the spec requires min_subcases="
                        f"{shortfall['required']} but the generator printed T="
                        f"{shortfall['worst']} (T across the {K} runs: "
                        f"{shortfall['counts']}). Print T >= "
                        f"{shortfall['required']} and emit that many independent "
                        f"sub-testcases, each with different data."
                    )
                error_context = "\n\n".join(parts)
                _log(verbose, f"    [spec {spec_repairs}/{MAX_SPEC_REPAIRS}] "
                              + "; ".join(
                                  ([diversity["reason"]] if diversity["degenerate"] else [])
                                  + (["chỉ hoán vị, giá trị tất định"] if diversity.get("cosmetic") else [])
                                  + (["sub-case trong tệp trùng nhau"] if intra_bad else [])
                                  + ([f"T={shortfall['worst']} < {shortfall['required']}"]
                                     if shortfall else [])))
                continue

            if shortfall:
                _log(verbose, f"    [GATE] T={shortfall['worst']} < min_subcases="
                              f"{shortfall['required']} — bộ sinh không sửa được")

            # Cổng SUY BIẾN ĐÁP ÁN: các tệp khác nhau về byte nhưng oracle trả CÙNG
            # một đáp án cho tất cả → family thực chất chỉ kiểm một tình huống. Đo
            # trên 1109_B: family "cấu trúc xoay" sinh 8 xâu toàn một chữ cái, cả 8
            # đều "Impossible", không bắt thêm được lời giải sai nào. Cổng đa dạng
            # input không thấy được chuyện này vì các input vẫn khác nhau.
            #
            # Không dựa vào target_answer / answer_space: LLM điền "1" cho mọi family
            # và answer_space lẫn giá trị bịa. Miễn các case mà một đáp án duy nhất
            # chính là bản chất (một-instance, giá trị đồng nhất) và case quy mô max.
            distinct_inputs = list(dict.fromkeys(generated_inputs))
            if (len(distinct_inputs) >= 3 and not single_instance and not uniform_values
                    and family.get("scale") != "max" and spec_repairs < MAX_SPEC_REPAIRS):
                probe = [run_oracle(oracle_code, language_id, x) for x in distinct_inputs]
                if all(p.get("ok") for p in probe):
                    answers = {p["stdout"].strip() for p in probe}
                    if len(answers) == 1:
                        spec_repairs += 1
                        only = next(iter(answers))
                        error_context = (
                            f"ANSWER COLLAPSE: all {len(distinct_inputs)} generated files are "
                            f"different, but the reference solution gives the SAME answer "
                            f"for every one of them ({only[:60]!r}). The family therefore "
                            f"tests a single situation {len(distinct_inputs)} times.\n"
                            f"Re-read the family structure and realise it in several "
                            f"genuinely different ways (different block/letters, parity, "
                            f"positions, counts) so that different files lead to different "
                            f"answers. Do NOT fall back to the most trivial instance (e.g. "
                            f"one repeated character) — that is usually what collapses the "
                            f"answer."
                        )
                        _log(verbose, f"    [spec {spec_repairs}/{MAX_SPEC_REPAIRS}] "
                                      f"suy biến đáp án: {len(distinct_inputs)} tệp đều ra "
                                      f"{only[:30]!r}")
                        continue

            break
        except RuntimeError as e:
            error_context = f"[Failed on TEST_INDEX={len(generated_inputs)}] " + str(e)[:1500]
            error_history.append(str(e)[:200].replace("\n", " "))

            sig = _error_signature(str(e))
            if _is_validator_failure(str(e)):
                signature_count[sig] = signature_count.get(sig, 0) + 1
                tag = f"validator {signature_count[sig]}/{STUCK_THRESHOLD}"
            else:
                generator_crashes += 1
                tag = f"gen-crash {generator_crashes}"
            # Nhãn cho biết lỗi thuộc loại nào và đang đếm tới đâu; `lượt` là ngân
            # sách sửa chung. range(max_repair + 1) chạy max_repair+1 lượt nên mẫu
            # số phải là max_repair+1 — trước đây in "[repair 11/10]" trông như lỗi.
            _log(verbose, f"    [{tag} | lượt {attempt + 1}/{max_repair + 1}] "
                          f"{_error_headline(str(e))}")

            # Bỏ cuộc SỚM chỉ áp dụng cho VALIDATOR TỪ CHỐI, không áp dụng cho
            # generator crash.
            #
            # Hai loại lỗi này khác hẳn nhau về khả năng cứu chữa:
            #   * validator từ chối lặp lại  -> kế hoạch đòi đầu vào mà đề CẤM.
            #     Không mã nguồn nào thoả được cả hai bên, nên sửa tiếp là đốt
            #     lượt vô ích; dừng ở lần thứ 5 là đúng.
            #   * generator crash (traceback) -> chỉ là BUG trong mã bộ sinh
            #     (thiếu biến, sai chỉ số, assert hụt). Mô hình hoàn toàn có thể
            #     sửa được, nên phải cho nó dùng HẾT ngân sách repair thay vì cắt
            #     ở lần thứ 5.
            if signature_count.get(sig, 0) >= STUCK_THRESHOLD:
                _log(verbose,
                     f"    [bỏ cuộc] validator từ chối cùng một lỗi {signature_count[sig]} "
                     f"lần — đặc tả họ kiểm thử nhiều khả năng MÂU THUẪN với đề bài "
                     f"(kế hoạch đòi hỏi đầu vào mà đề cấm). Sửa generator vô ích.")
                return None

            if attempt == max_repair:
                return None
            continue

    # Khử trùng lặp TRƯỚC khi chạy oracle: một tệp trùng y hệt tệp trước không
    # kiểm tra thêm được gì, nhưng vẫn tốn một lần chạy oracle lúc sinh và một
    # lần chấm cho MỖI bài nộp lúc benchmark. Giữ thứ tự xuất hiện đầu tiên.
    seen: set[str] = set()
    deduped = []
    for inp in generated_inputs:
        if inp not in seen:
            seen.add(inp)
            deduped.append(inp)
    dropped = len(generated_inputs) - len(deduped)
    if dropped:
        _log(verbose, f"    [dedupe] bỏ {dropped}/{len(generated_inputs)} tệp trùng lặp, "
                      f"còn {len(deduped)}")
    generated_inputs = deduped

    # Thực thi oracle
    oracle_outputs = []
    total_time = 0.0
    for full_input in generated_inputs:
        oracle_res = run_oracle(oracle_code, language_id, full_input)
        if not oracle_res["ok"]:
            _log(verbose, f"    [oracle error] {oracle_res['status']}")
            if oracle_res.get("stderr"):
                _log(verbose, f"      {oracle_res['stderr'][:200]}")
            return None
        oracle_outputs.append(oracle_res["stdout"])
        total_time += oracle_res.get("time", 0.0)

    # Giờ đã có đáp án oracle, tính lại để lấy answer_line_ratio: tỷ lệ này cho
    # biết một lời giải chỉ in hằng số có qua được tệp này không.
    intra = intra_case_diversity(generated_inputs, oracle_outputs,
                                 capability.get("multi_test_case", False))

    # Lưu các tạo phẩm (artefacts) của trường hợp kiểm thử (sử dụng compiled_family để _audit.json chứa đặc tả đã được bổ sung)
    family_dir = cat_dir / f"{idx:02d}_{_slug(name)}"
    save_synthesis_multi(gen_result, family_dir, compiled_family, generated_inputs, oracle_outputs)

    # Giai đoạn 5 — Đánh giá đa bộ giải (tùy chọn)
    eval_result = None
    if solver_pool:
        try:
            eval_result = evaluate_testcase_multi(generated_inputs, oracle_outputs, solver_pool)
            save_evaluation(eval_result, family_dir)
            m = eval_result["metrics"]
            _log(verbose,
                 f"    [eval] kill_rate={m['kill_rate']:.2f}  "
                 f"disagreement={m['solver_disagreement']:.2f}  "
                 f"killed={m['killed']}")
        except Exception as e:
            _log(verbose, f"    [eval error] {e}")

    total_size = sum(len(inp) for inp in generated_inputs)
    total_lines = sum(out.count("\n") for out in oracle_outputs)
    _log(verbose,
         f"    -> saved {family_dir.name}  "
         f"({len(generated_inputs)} files"
         + (f" [bỏ {dropped} trùng]" if dropped else "")
         + f", {total_size} bytes in, {total_lines} lines out, "
           f"{total_time:.3f}s)")
    if diversity.get("degenerate"):
        _log(verbose, f"       [GATE] {diversity['reason']} — họ này thực chất chỉ có 1 test")

    entry = {
        "theme": family.get("theme", "freeform"),
        "case": family.get("case", ""),
        "taxonomy_key": family.get("taxonomy_key", ""),
        "priority": family.get("priority", ""),
        "scale": family.get("scale", ""),
        "name": name,
        "dir": str(family_dir),
        "input_bytes": total_size,
        "output_lines": total_lines,
        "oracle_time": total_time,
        "oracle_memory": oracle_res["memory"] if oracle_res else 0,
        "oracle_output": oracle_outputs[0] if oracle_outputs else "",  # for output distribution analysis
        "target_answer": family.get("target_answer", ""),  # declared target
        "single_instance": single_instance,
        "uniform_values": uniform_values,
        "input_diversity": diversity,
        "subcase_shortfall": shortfall,
        "generator_randomness": static,
        "intra_case_diversity": intra,
    }
    if eval_result:
        entry["metrics"] = eval_result["metrics"]
    return entry

# --------------------------------------------------------------------------- #
# Bộ điều phối chính
# --------------------------------------------------------------------------- #

def generate_judge(
        problem_statement: str,
        oracle_code: str,
        language_id: int,
        out_dir: str = "tests_out",
        max_per_category: int | None = None,
        solver_pool: list[dict] | None = None,
        verbose: bool = True,
        files_per_family: int = 2,
        eval_during_generation: bool = False,
        constraints: dict | None = None,
        use_taxonomy: bool = True,
        min_priority: str = "medium",
) -> dict:
    """
    Quy trình đầy đủ gồm 3 giai đoạn:
      PROMPT1 → phân tích năng lực (capability analysis)
      PROMPT2 → kế hoạch kiểm thử (dương tính / âm tính / hiệu năng)
      PROMPT3 → bộ sinh + bộ kiểm định cho từng họ trường hợp kiểm thử
      + thực thi oracle + đánh giá đa bộ giải (tùy chọn)

    solver_pool (tùy chọn, Giai đoạn 5):
      [{"code": "...", "language_id": 71, "label": "brute_force"}, ...]

    Bố cục đầu ra:
      out_dir/capability.json
      out_dir/test_plan.json
      out_dir/positive/<i>_<name>/input.txt + output.txt + _generator.py + ...
      out_dir/negative/...
      out_dir/performance/...
      out_dir/summary.json
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _log(verbose, "=" * 60)

    _LANG_NAME = {v: k for k, v in LANG.items()}
    oracle_lang = _LANG_NAME.get(language_id, "unknown")

    # ---- Phase 0 — Trích xuất ràng buộc + test mẫu (dùng lại cho cả 3 giai đoạn sau) ----
    _log(verbose, "PHASE 0  Constraint & Sample Extraction")
    _log(verbose, "=" * 60)
    # Bên gọi có thể truyền sẵn `constraints` (benchmark đã trích để kiểm chứng
    # oracle từ trước) — khi đó bỏ qua lời gọi LLM lặp lại.
    constraints = constraints or extract_constraints(problem_statement)
    (out / "constraints.json").write_text(
        json.dumps(constraints, ensure_ascii=False, indent=2), encoding="utf-8")
    _log(verbose, f"  variables : {[v.get('name') for v in constraints.get('variables', [])]}")
    _log(verbose, f"  samples   : {len(constraints.get('sample_inputs', []))}")
    if err := constraints.get("_error"):
        _log(verbose, f"  [warn] {err}")

    # ---- Phase 1 ----
    _log(verbose, "\n" + "=" * 60)
    _log(verbose, "PHASE 1  Capability Analysis")
    _log(verbose, "=" * 60)
    capability = analyze_capability(problem_statement, oracle_code, oracle_lang, constraints)
    # Các câu "it is guaranteed that ..." trước đây chỉ tới được bước LẬP KẾ HOẠCH,
    # không tới bộ sinh — nên bộ sinh không biết input bắt buộc phải là palindrome
    # (1109_B) và validator từ chối 5 lần liên tiếp. Gắn vào capability để
    # compile_dsl chuyển thành ràng buộc cứng trong spec của MỌI family.
    capability["_guarantees"] = list(constraints.get("guarantees") or [])
    save_capability(capability, out)
    _log(verbose, f"  algorithms : {capability.get('required_algorithms', [])}")
    if cx := capability.get("complexity_expectations"):
        oc = cx.get("oracle_complexity", {})
        _log(verbose, f"  complexity : oracle={cx.get('expected')} "
                      f"({oc.get('est_ops_str', '?')} ops)  "
                      f"budget={cx.get('budget_ops', 0):.2e}  "
                      f"[{cx.get('source')}, conf={cx.get('confidence', 0):.2f}]")
        if deriv := oc.get("derivation"):
            _log(verbose, f"               why: {deriv}")
        for t in cx.get("tle", []):
            _log(verbose, f"               TLE {t['label']:<12} ~{t['est_ops_str']} ops  {t.get('reason', '')[:60]}")
        for t in cx.get("borderline", []):
            _log(verbose, f"               [borderline] {t['label']} ~{t['est_ops_str']} ops")
        for w in cx.get("warnings", []):
            _log(verbose, f"               [warn] {w}")
    if ans := capability.get("answer_space", {}):
        _log(verbose, f"  answer_space : type={ans.get('type')}  "
                      f"values={ans.get('values')}  "
                      f"trivial={ans.get('trivial_outputs')}")

    # ---- Phase 2 ----
    _log(verbose, "\n" + "=" * 60)
    _log(verbose, "PHASE 2  Test Planning")
    _log(verbose, "=" * 60)
    test_plan = plan_tests(problem_statement, capability, oracle_code, oracle_lang,
                           constraints=constraints, use_taxonomy=use_taxonomy,
                           min_priority=min_priority)
    save_plan(test_plan, out)
    if report := test_plan.get("_validation_report", {}):
        _log(verbose, f"  DSL validation: {report.get('kept')} valid, "
                      f"{len(report.get('removed', []))} removed")
        for w in report.get("warnings", []):
            _log(verbose, f"  [warn] {w}")
    if tx := test_plan.get("_taxonomy"):
        _log(verbose, f"  taxonomy: {tx.get('themes_selected')}/{tx.get('themes_total')} chủ đề, "
                      f"giữ {tx.get('cases_kept')}/{tx.get('cases_considered')} trường hợp "
                      f"({(tx.get('buildable_rate') or 0) * 100:.0f}% dựng được), "
                      f"lọc >= {tx.get('min_priority')}")
        _log(verbose, f"            chủ đề: {tx.get('themes')}")
        _log(verbose, f"            ưu tiên: {tx.get('by_priority')}")

    # ---- Build LLM-supervised Validator (once, reused for all families) ----
    _log(verbose, "\n" + "=" * 60)
    _log(verbose, "PHASE 0.3  Building LLM-supervised Validator")
    _log(verbose, "=" * 60)
    validator_code = build_validator(capability, problem_statement, verbose=verbose,
                                     constraints=constraints)
    (out / "_validator.py").write_text(validator_code, encoding="utf-8")
    _log(verbose, f"  Validator saved to {out / '_validator.py'}")

    # ---- Phase 0.4: Problem-specific hidden patterns ----
    # Chạy SAU validator vì prompt đọc validator như nguồn "hợp lệ" có thẩm quyền.
    # Sinh thêm các family mà điểm gãy đến từ LOGIC RIÊNG của bài (bất biến, luật
    # phá hoà, thuật toán dự kiến) — thứ mà test biên/lớn/suy biến chung không
    # chạm tới. Tên mọi family đã có được truyền vào để tránh sinh lại cái đã có.
    _log(verbose, "\n" + "=" * 60)
    _log(verbose, "PHASE 0.4  Problem-specific Hidden Patterns")
    _log(verbose, "=" * 60)
    existing_names = [f.get("name", "") for f in test_plan.get("families", [])]
    hidden_families = plan_hidden_patterns(
        problem_statement, constraints, oracle_code, validator_code,
        existing_names, verbose=verbose)
    if hidden_families:
        test_plan.setdefault("families", []).extend(hidden_families)
        save_plan(test_plan, out)          # ghi lại plan đã bổ sung
        _log(verbose, f"  +{len(hidden_families)} family pattern ẩn: "
                      f"{[f['name'] for f in hidden_families]}")
    else:
        _log(verbose, "  không có pattern ẩn nào (bài ít logic riêng, hoặc đã phủ hết)")

    # ---- Build trivial solvers (auto-injected into pool to measure false-positive risk) ----
    trivial_solvers = build_trivial_solvers(capability)
    trivial_labels = [s["label"] for s in trivial_solvers]
    # HAI PHA RẠCH RÒI (mặc định): pha sinh chỉ chạy generator + oracle, không
    # chấm bất kỳ bộ giải nào. Toàn bộ việc chấm dồn về pha sau, trên TRỌN BỘ
    # test đã sinh. Đổi lại là mất vòng phản hồi đóng góp biên — nó cần biết
    # từng family bắt được ai NGAY khi sinh xong thì mới sinh lại được.
    if eval_during_generation:
        effective_pool = (solver_pool or []) + trivial_solvers
        real_pool_size = len(solver_pool or [])
    else:
        effective_pool = []
        real_pool_size = 0
        if solver_pool:
            _log(verbose, f"\n  Hai pha rạch ròi: bỏ qua chấm xen kẽ "
                          f"({len(solver_pool)} bộ giải dev + {len(trivial_solvers)} trivial "
                          f"sẽ được chấm ở pha sau trên trọn bộ test)")
    # Tập luỹ tích các lời giải sai đã bị BẤT KỲ family nào bắt. Dùng để đo đóng
    # góp biên của từng family mới thay vì kill-rate tuyệt đối.
    already_killed: set[str] = set()
    # Chỉ báo "đã tiêm" khi THẬT SỰ tiêm vào pool chấm xen kẽ. Ở chế độ hai pha
    # chúng không được tiêm vào đâu cả — dòng này in vô điều kiện sẽ mâu thuẫn
    # trực tiếp với dòng "bỏ qua chấm xen kẽ" ngay phía trên.
    if trivial_solvers and eval_during_generation:
        _log(verbose, f"\n  Đã tiêm {len(trivial_solvers)} trivial solver vào pool "
                      f"chấm xen kẽ: {trivial_labels}")

    # ---- Phase 3 + 4 ----
    _log(verbose, "\n" + "=" * 60)
    _log(verbose, "PHASE 3+4  Generator Synthesis + Execution")
    _log(verbose, "=" * 60)

    # Kế hoạch giờ là MỘT danh sách phẳng. Ba nhãn positive/negative/performance
    # đã bị bỏ: chúng gây ba lần xoá family im lặng, và đo trên dữ liệu thật thì
    # không dự báo được family nào bắt được lời giải sai. Mỗi family giờ mang
    # `theme` + `case` của taxonomy, và thư mục cũng chia theo chủ đề.
    families_all = flatten_families(test_plan)
    if max_per_category:
        # Hidden families được nối vào CUỐI danh sách, nên cắt thẳng `[:N]` sẽ xoá
        # mất chúng trước tiên. Chúng là các ca hiếm-nhưng-chí-mạng do PHASE 0.4
        # suy ra riêng cho bài — không được để giới hạn "xem nhanh" nuốt mất. Cắt
        # phần taxonomy, GIỮ trọn hidden, rồi ghép lại thành một danh sách duy nhất.
        hidden = [f for f in families_all
                  if f.get("test_intent") == "problem_specific_hidden"]
        capped = [f for f in families_all
                  if f.get("test_intent") != "problem_specific_hidden"][:max_per_category]
        families_all = capped + hidden

    by_theme_count: dict[str, int] = {}
    for f in families_all:
        t = f.get("theme", "freeform")
        by_theme_count[t] = by_theme_count.get(t, 0) + 1

    summary: dict = {
        "capability": capability,
        "test_plan_summary": by_theme_count,
        # Báo cáo độ phủ taxonomy: bao nhiêu chủ đề khớp, bao nhiêu trường hợp
        # được duyệt và bao nhiêu dựng được. Đây là đại lượng đếm được thay cho
        # "LLM nghĩ ra được mấy family".
        "taxonomy": test_plan.get("_taxonomy"),
        "results": [],
        "total_saved": 0,
    }

    _log(verbose, f"\n-- {len(families_all)} family qua {len(by_theme_count)} chủ đề: "
                  f"{by_theme_count} --")
    for i, family in enumerate(families_all):
        # Thư mục chia theo CHỦ ĐỀ taxonomy thay vì positive/negative/performance:
        # bench_out/<ID>/geometry/00_collinear/ mang nhiều thông tin hơn hẳn.
        cat_dir = out / family.get("theme", "freeform")
        cat_dir.mkdir(parents=True, exist_ok=True)
        # MỘT family lỗi KHÔNG được kéo sập cả bài. Trước đây một exception ở
        # _process_family (ví dụ compile_dsl gặp trường list) làm chết toàn bộ
        # generate_judge SAU KHI đã sinh xong hàng chục family — test nằm trên đĩa
        # nhưng bài không bao giờ tới bước chấm. Nuốt lỗi từng family, bỏ qua và đi
        # tiếp; các family còn lại vẫn dùng được.
        try:
            entry = _process_family(
                family, i, problem_statement,
                oracle_code, language_id, oracle_lang,
                cat_dir, effective_pool,
                capability, validator_code, verbose,
                files_per_family=files_per_family,
            )
        except Exception as e:
            _log(verbose, f"    [family lỗi] {family.get('name', i)}: "
                          f"{type(e).__name__}: {e} — bỏ qua family này")
            continue
        if entry:
            entry["trivial_labels"] = trivial_labels

        # ---- Vòng phản hồi kill-rate ----
        # Đa dạng không phải sức mạnh: năm tệp khác nhau nhưng đều là tam giác
        # nhỏ thì vẫn không giết được lời giải sai nào. Nếu một họ đối kháng
        # không loại được bộ giải nào trong pool, sinh lại đúng một lần với
        # phản hồi cụ thể. Family positive được miễn — nhiệm vụ của nó là xác
        # nhận tính đúng đắn, không phải giết ai.
        # Phải đo trên lời giải sai THẬT, loại các trivial solver ra. Chúng
        # được tiêm vào pool nên `kill_rate` gần như không bao giờ bằng 0;
        # một family chỉ giết được bộ in hằng số vẫn trông "ổn" trong khi nó
        # chẳng phân biệt được lời giải nào có thuật toán thực sự.
        # Đo ĐÓNG GÓP BIÊN, không phải kill-rate tuyệt đối. Một family giết
        # đúng những lời giải mà các family trước đã giết thì không thêm được
        # gì cho bộ test, dù kill-rate của nó trông đẹp. Đo trên 1017_E: 6
        # family giết tổng cộng chỉ 4 lời giải riêng biệt, trong đó 2 cái bị
        # 4/6 family giết trùng nhau.
        killed_now = set(killed_labels(entry)) - set(trivial_labels) if entry else set()
        new_kills = killed_now - already_killed
        # KHÔNG miễn trừ family positive nữa. Miễn trừ dựa trên giả định rằng
        # "positive chỉ để xác nhận tính đúng đắn nên không cần giết ai" —
        # nhưng một family positive ở quy mô cực đại vẫn loại được lời giải
        # quá chậm, và đo được thì cả 4 family positive đều đóng góp biên = 0
        # trong khi không cái nào từng được sinh lại.
        if entry and real_pool_size and not new_kills:
            reason = ("không giết được lời giải sai nào"
                      if not killed_now else
                      f"chỉ giết lại {len(killed_now)} lời giải mà family trước đã bắt")
            _log(verbose, f"    [đóng góp biên = 0] {reason} — sinh lại với phản hồi")
            retry = _process_family(
                family, i, problem_statement,
                oracle_code, language_id, oracle_lang,
                cat_dir, effective_pool,
                capability, validator_code, verbose,
                files_per_family=files_per_family,
                feedback=(
                    f"THIS FAMILY ADDS NOTHING. The previous generator for "
                    f"'{name_of(family)}' produced valid input that either every "
                    f"candidate solution answered correctly, or that only caught "
                    f"solutions ALREADY caught by earlier families "
                    f"({sorted(already_killed) or 'none yet'}). Either way it "
                    f"contributes no new discriminating power.\n"
                    f"The family targets: {family.get('targets') or family.get('purpose', '')}\n"
                    f"Make the input genuinely hard along THAT axis. Concretely: "
                    f"push sizes toward the legal maximum, drive values to the "
                    f"extremes of their range, and build the DEGENERATE "
                    f"configuration the target describes (collinear/duplicate/"
                    f"boundary/overflow-inducing) rather than a small generic "
                    f"instance. A tiny well-behaved input never separates a "
                    f"correct solution from a wrong one."
                ),
            )
            # Sinh lại KHÔNG bảo đảm tốt hơn — đã quan sát bản mới vừa không
            # giết thêm được ai vừa suy biến thành 5 tệp giống hệt nhau. Chỉ
            # thay khi thực sự tốt hơn, nếu không giữ nguyên bản cũ.
            retry_new = (set(killed_labels(retry)) - set(trivial_labels) - already_killed) if retry else set()
            if retry and (retry_new or
                          entry_quality(retry, trivial_labels) > entry_quality(entry, trivial_labels)):
                kills = len(retry_new)
                # Nói đúng lý do thay: `entry_quality` còn phân định hoà bằng
                # tính suy biến và kích thước, nên "tốt hơn" không đồng nghĩa
                # với "giết được thêm ai".
                why = (f"bắt thêm {kills} lời giải MỚI" if kills
                       else "không bắt thêm ai mới, chỉ hơn về đa dạng/kích thước")
                _log(verbose, f"    [sinh lại] nhận bản mới — {why}")
                entry = retry
            else:
                _log(verbose, "    [sinh lại] bản mới không tốt hơn — giữ bản cũ")

        if entry:
            gained = set(killed_labels(entry)) - set(trivial_labels) - already_killed
            already_killed |= set(killed_labels(entry)) - set(trivial_labels)
            entry["marginal_kills"] = sorted(gained)
            summary["results"].append(entry)
            summary["total_saved"] += 1

    # ---- Summary + Quality Gates ----
    _log(verbose, "\n" + "=" * 60)
    _log(verbose, f"Done: {summary['total_saved']} testcases saved to {out_dir}/")

    # Gate F.1 — Category coverage
    by_theme = {}
    for r in summary["results"]:
        by_theme[r.get("theme", "?")] = by_theme.get(r.get("theme", "?"), 0) + 1
    _log(verbose, f"  Theo chủ đề: {by_theme}")
    if not summary["results"]:
        _log(verbose, "  [GATE] WARNING: không lưu được family nào — xem lỗi bộ sinh")

    # Gate D — Output distribution analysis
    if summary["results"]:
        dist = output_distribution(summary["results"])
        summary["output_distribution"] = dist
        _log(verbose, f"  Output distribution: {dist['distinct_outputs']} distinct, "
                      f"dominant={dist['dominant_output']!r} ({dist['dominant_ratio'] * 100:.0f}%)")
        if warn := detect_trivial_vulnerability(dist):
            _log(verbose, f"  [GATE] {warn}")

        # Check target_answer mismatches
        mismatches = check_target_matches(summary["results"])
        if mismatches:
            _log(verbose, f"  [GATE] {len(mismatches)} target_answer mismatch(es):")
            for m in mismatches:
                _log(verbose, f"    {m}")

    # Gate E — Trivial solver killing
    if trivial_labels and summary["results"]:
        triv_summary = summarize_trivial_killing(summary["results"], trivial_labels)
        summary["trivial_killing"] = triv_summary
        if triv_summary["all_trivial_killed"]:
            _log(verbose, f"  [GATE] OK: all trivial solvers killed — {triv_summary['kill_summary']}")
        else:
            survivors = triv_summary["trivial_survivors"]
            _log(verbose, f"  [GATE] FAIL: trivial solver(s) NOT killed: {survivors}")
            _log(verbose, f"         This means a solver that hardcodes the answer may AC!")

    # Gate G - Diversity metrics
    if summary["results"]:
        profile = size_profile(summary["results"])
        summary["size_profile"] = profile
        if profile["tiny_families"] > 0:
            _log(verbose, f"  [GATE] {profile['tiny_families']} family quá nhỏ (<500B) — nghi test sinh cứng")

        # Gate G.2 — bộ sinh có thật sự ngẫu nhiên không
        dprof = diversity_profile(summary["results"])
        summary["diversity_profile"] = dprof
        _log(verbose, f"  Đa dạng đầu vào: {dprof['mean_distinct_ratio'] * 100:.0f}% tệp phân biệt "
                      f"| trong mỗi tệp: dữ liệu {dprof['mean_intra_input_ratio'] * 100:.0f}%, "
                      f"đáp án {dprof['mean_intra_answer_ratio'] * 100:.0f}% dòng phân biệt")
        if uni := dprof["single_answer_families"]:
            _log(verbose, f"  [GATE] {len(uni)} family mà cả tệp chỉ có MỘT đáp án: {uni}")
            _log(verbose, "         Một lời giải chỉ in hằng số cũng qua được các tệp này. "
                          "Chấp nhận được nếu family cố ý ép về một target_answer.")
        if deg := dprof["degenerate_families"]:
            _log(verbose, f"  [GATE] {len(deg)} family sinh ra các tệp GIỐNG HỆT NHAU: {deg}")
            _log(verbose, "         Bộ sinh phớt lờ TEST_INDEX — mỗi family này thực chất chỉ có 1 test.")
        if part := dprof["partial_duplicate_families"]:
            _log(verbose, f"  [GATE] {len(part)} family có tệp trùng lặp một phần: {part}")

    # Average kill rate (excluding trivial solvers)
    if summary["total_saved"] and (solver_pool or trivial_solvers):
        kills = [r["metrics"]["kill_rate"] for r in summary["results"] if "metrics" in r]
        if kills:
            _log(verbose, f"  Average kill rate (incl. trivial): {sum(kills) / len(kills):.2f}")

    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
