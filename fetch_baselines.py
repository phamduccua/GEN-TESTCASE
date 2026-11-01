"""
Lấy bộ test ĐÃ CÔNG BỐ của các baseline cho mọi bài trong eval/manifest.json.

  ccplus_5x   ByteDance-Seed/Code-Contests-Plus, ccplus_5x/   (bản CC+ mạnh nhất)
  ccplus_1x   ByteDance-Seed/Code-Contests-Plus, ccplus_1x/
  hardtests   sigcp/hardtests_tests, data/
  codecontests_o  caijanfeng/CodeContests-O, data/ (train/valid/test), test = corner_cases

Dùng test công bố chứ không sinh lại: con số baseline phải là của ĐÚNG bộ test mà
paper gốc phát hành (sinh lại phụ thuộc phiên bản trình biên dịch/thư viện).

Vì sao đọc TUẦN TỰ bằng pyarrow chứ không truy vấn DuckDB như các notebook cũ:
mỗi shard của cả hai dataset chỉ có MỘT row group (HardTests ~3 GB / 206 bài, CC+
5x ~10 GB / 300 bài). DuckDB nạp nguyên cột test_cases của row group vào RAM → hết
bộ nhớ ngay ở bài đầu tiên (đo trên train-00000). Ở đây:
  1. đọc RIÊNG cột id (vài KB) để biết shard có bài nào cần và ở dòng nào;
  2. duyệt từng dòng (`iter_batches(batch_size=1)`, buffer 8 MB) chỉ trên cột
     input → RAM chỉ giữ test của MỘT bài; output công bố không được tải;
  3. dừng ngay sau dòng cần lấy cuối cùng của shard.
Đầu ra: INPUT ghi ra eval/suites/<nguồn>/<ID>/ (đáp án do đa số S+ quyết định).
Có resume theo shard (eval/raw/<nguồn>_state.json).

Cách chạy (cần mạng):
    python fetch_baselines.py --source ccplus_5x
    python fetch_baselines.py --source hardtests --shards 0-9
"""

from __future__ import annotations

import argparse
import base64
import codecs
import json
import struct
import zlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, list_repo_files

from pipelines.suites import write_suite

ROOT = Path(__file__).parent
EVAL = ROOT / "eval"
READ_BUFFER = 8 << 20
MAX_PASSES = 4          # số lượt duyệt lại các shard lỗi
RETRY_WAIT = 120        # giây chờ giữa hai lượt

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass


@dataclass(frozen=True)
class Source:
    repo: str
    prefix: str             # thư mục shard trong repo
    id_col: str
    input_col: str          # cột lá chứa input (đường dẫn lồng của parquet)
    json_cases: bool = False   # test_cases là chuỗi JSON (HardTests)
    source_filter: str = ""    # giá trị cột `source` cần giữ (CC+ trộn nhiều nguồn)
    lower_prefix: str = ""     # quy ước id: "codeforces_" + id viết thường (HardTests)
    extra_cols: tuple = ()     # cột nhỏ lưu kèm để đối chiếu
    name_sep: str = ""         # cột id là "ID<sep>Tiêu đề" (CodeContests-O: "1617_B. GCD Problem")

    def to_remote(self, problem_id: str) -> str:
        return f"{self.lower_prefix}{problem_id.lower()}" if self.lower_prefix else problem_id

    def key(self, remote: str | None) -> str | None:
        """Giá trị cột id trong shard → khoá để so với `to_remote(id cục bộ)`."""
        if remote and self.name_sep:
            return remote.split(self.name_sep, 1)[0].strip()
        return remote


_CC = dict(repo="ByteDance-Seed/Code-Contests-Plus", id_col="id",
           input_col="test_cases.list.element.input", source_filter="Codeforces",
           extra_cols=("true_positive_rate", "true_negative_rate"))
SOURCES = {
    "ccplus_5x": Source(prefix="ccplus_5x/", **_CC),
    "ccplus_1x": Source(prefix="ccplus_1x/", **_CC),
    # mapping: test nào do generator nào của HardTests sinh (LLMGen/RPGen/SPGen/HackGen).
    "hardtests": Source("sigcp/hardtests_tests", "data/", "pid", "test_cases",
                        json_cases=True, lower_prefix="codeforces_", extra_cols=("mapping",)),
    # Bộ test cuối của CodeContests-O = corner_cases (input.stdin); các vòng lặp trước
    # nằm ở `results`, không tải. Lưu ý giao thức: bộ này được tối ưu trên chính tập
    # lời giải đánh giá của họ (xem docs/evaluation.md, mục 4).
    "codecontests_o": Source("caijanfeng/CodeContests-O", "data/", "name",
                             "corner_cases.list.element.input", name_sep="."),
}


DECOMPRESS_CHUNK = 8 << 20


def _pickle_str_header(data: bytes) -> tuple[int, int]:
    """
    Đầu một pickle CHỈ chứa một chuỗi: PROTO, [FRAME], BINUNICODE* → (vị trí bắt
    đầu chuỗi, độ dài byte). Opcode khác → từ chối.

    Không dùng pickle.loads: dữ liệu tải từ internet, unpickle tuỳ ý = chạy mã tuỳ ý.
    """
    i = 0
    if data[i:i + 1] == b"\x80":                 # PROTO n
        i += 2
    if data[i:i + 1] == b"\x95":                 # FRAME <8 byte>
        i += 9
    op = data[i:i + 1]
    if op == b"\x8c":                            # SHORT_BINUNICODE <1 byte len>
        return i + 2, data[i + 1]
    if op == b"X":                               # BINUNICODE <4 byte len>
        return i + 5, struct.unpack("<I", data[i + 1:i + 5])[0]
    if op == b"\x8d":                            # BINUNICODE8 <8 byte len>
        return i + 9, struct.unpack("<Q", data[i + 1:i + 9])[0]
    raise ValueError(f"pickle không phải một chuỗi đơn (opcode {op!r}) — từ chối")


def _check_pickle_tail(tail: bytes) -> None:
    memo = {b"\x94": 1, b"q": 2, b"r": 5}        # MEMOIZE / BINPUT / LONG_BINPUT
    j = memo.get(tail[:1], 0)
    if tail[j:] != b".":                         # STOP và hết
        raise ValueError("pickle có thêm dữ liệu sau chuỗi — từ chối")


def _item_input(c) -> str | None:
    if isinstance(c, dict):
        c = c.get("input")
    elif isinstance(c, (list, tuple)):
        c = c[0] if c else None
    if isinstance(c, dict):                     # CodeContests-O: input = {"stdin": ...}
        c = c.get("stdin")
    return str(c) if c else None


class _JsonArrayItems:
    """Tách lần lượt các phần tử của một mảng JSON đến theo từng mẩu văn bản."""

    def __init__(self) -> None:
        self.buf, self.started, self.done = "", False, False
        self.dec = json.JSONDecoder()

    def feed(self, text: str) -> list:
        self.buf += text
        out = []
        while not self.done:
            b = self.buf.lstrip(" \t\r\n,")
            if not self.started:
                if not b:
                    break
                if b[0] != "[":
                    raise ValueError("test_cases không phải mảng JSON")
                b, self.started = b[1:], True
                self.buf = b
                continue
            if not b:
                self.buf = b
                break
            if b[0] == "]":
                self.done, self.buf = True, ""
                break
            try:
                obj, end = self.dec.raw_decode(b)
            except json.JSONDecodeError:         # phần tử chưa về đủ — chờ mẩu sau
                self.buf = b
                break
            out.append(obj)
            self.buf = b[end:]
        return out

    def close(self) -> None:
        if not self.done:
            raise ValueError("mảng JSON bị cụt")


def iter_hardtests_inputs(payload: str):
    """
    Input của test_cases HardTests — base64(zlib(pickle(chuỗi JSON))) hoặc JSON trần —
    đọc THEO LUỒNG: một bài có thể giải nén ra hàng GB JSON (MemoryError khi
    json.loads cả chuỗi), nên chỉ giữ trong RAM đúng một phần tử mỗi lúc.
    """
    s = payload.lstrip()
    if s[:1] in "[{":
        for c in json.loads(s):
            if (x := _item_input(c)) is not None:
                yield x
        return
    raw = base64.b64decode(s)
    z = zlib.decompressobj()
    utf8 = codecs.getincrementaldecoder("utf-8")()
    items = _JsonArrayItems()
    pending, left, pos = b"", None, 0
    while pos < len(raw) or pending:
        if pos < len(raw):
            pending += z.decompress(raw[pos:pos + DECOMPRESS_CHUNK])
            pos += DECOMPRESS_CHUNK
        else:
            pending += z.flush()
        if left is None:                          # còn đang đọc đầu pickle
            if len(pending) < 32 and pos < len(raw):
                continue
            start, left = _pickle_str_header(pending)
            pending = pending[start:]
        take, pending = pending[:left], pending[left:]
        left -= len(take)
        for c in items.feed(utf8.decode(take, final=(left == 0))):
            if (x := _item_input(c)) is not None:
                yield x
        if left == 0:
            _check_pickle_tail(pending + z.flush())
            break
        if pos >= len(raw) and not take:
            raise ValueError("pickle bị cụt")
    items.close()


def iter_arrow_inputs(cell):
    """
    Input của một ô list<struct<input,...>> (hoặc list<string>) của pyarrow — lấy
    TỪNG chuỗi một thay vì `cell.as_py()` (dựng cả danh sách → nhân đôi bộ nhớ).
    """
    if not cell.is_valid:
        return
    values = cell.values
    if hasattr(values, "field"):                 # StructArray
        values = values.field("input")
    if hasattr(values, "field") and values.type.get_field_index("stdin") >= 0:
        values = values.field("stdin")           # CodeContests-O: input = struct<stdin>
    for v in values:
        if v.is_valid and (x := v.as_py()):
            yield x


def decode_hardtests(payload: str) -> list[str]:
    """Danh sách input của một payload HardTests (dùng cho kiểm thử/bài nhỏ)."""
    return list(iter_hardtests_inputs(payload))


def case_inputs(cases, json_cases: bool) -> list[str]:
    """
    Danh sách input của một bài. HardTests: payload mã hoá [{"input","output"}|[in,out]];
    CC+: list input đã được chọn sẵn ở cột lá (hoặc list struct nếu đọc cả cột).
    """
    if json_cases and isinstance(cases, (str, bytes)):
        return decode_hardtests(cases if isinstance(cases, str) else cases.decode())
    return [x for c in cases or [] if (x := _item_input(c)) is not None]


def parse_range(spec: str, n: int) -> list[int]:
    if not spec:
        return list(range(n))
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return [i for i in out if i < n]


def fetch_shard(fs: HfFileSystem, src: Source, name: str, wanted: dict[str, str],
                out_root: Path) -> dict[str, dict]:
    """Ghi input của các bài cần trong một shard. Trả {id cục bộ: thông tin}."""
    path = f"datasets/{src.repo}/{name}"
    with fs.open(path, block_size=READ_BUFFER) as fh:
        pf = pq.ParquetFile(fh, buffer_size=READ_BUFFER, pre_buffer=False)
        key_cols = [src.id_col] + (["source"] if src.source_filter else [])
        keys = pf.read(columns=key_cols)
        ids = [src.key(x) for x in keys.column(src.id_col).to_pylist()]
        srcs = keys.column("source").to_pylist() if src.source_filter else [None] * len(ids)
        rows = {i for i, (pid, s) in enumerate(zip(ids, srcs))
                if pid in wanted and (not src.source_filter or s == src.source_filter)}
        if not rows:
            return {}
        extra = pf.read(columns=list(src.extra_cols)).to_pylist() if src.extra_cols else None

        found, last = {}, max(rows)
        cols = [src.id_col, src.input_col]
        for i, batch in enumerate(pf.iter_batches(batch_size=1, columns=cols)):
            if i in rows:
                pid = src.key(batch.column(0)[0].as_py())
                # Ghi thẳng từng input ra đĩa, không bao giờ dựng cả danh sách test của
                # bài thành đối tượng Python (một bài CC+ 5x có thể vài trăm MB – GB).
                inputs = (iter_hardtests_inputs(batch.column(1)[0].as_py()) if src.json_cases
                          else iter_arrow_inputs(batch.column(1)[0]))
                meta = {"source": f"{src.repo}/{name}", "remote_id": pid,
                        **({k: extra[i][k] for k in src.extra_cols} if extra else {})}
                # Bài có trong dataset nhưng không có test (CC+ 5x để rỗng một số bài) → coi như
                # baseline không có bài đó; thư mục rỗng thì scan_suite trả [] → bộ vắng mặt.
                d = write_suite(out_root, wanted[pid], inputs, meta)
                n = json.loads((d / "_source.json").read_text(encoding="utf-8"))["n_tests"]
                found[wanted[pid]] = {"shard": name, "n_tests": n}
            if i >= last:
                break                       # khỏi tải phần còn lại của shard
        return found


def main() -> None:
    ap = argparse.ArgumentParser(description="Lấy bộ test baseline đã công bố theo danh sách bài")
    ap.add_argument("--source", choices=sorted(SOURCES), required=True)
    ap.add_argument("--manifest", default=str(EVAL / "manifest.json"))
    ap.add_argument("--ids", default="", help="thay cho manifest (để thử)")
    ap.add_argument("--shards", default="", help="chỉ số shard, vd 0-9,20 (mặc định: tất cả)")
    args = ap.parse_args()

    src = SOURCES[args.source]
    ids = ([x.strip() for x in args.ids.split(",") if x.strip()] or
           [p["id"] for p in json.loads(Path(args.manifest).read_text(encoding="utf-8"))["problems"]])
    wanted = {src.to_remote(i): i for i in ids}
    shards = sorted(f for f in list_repo_files(src.repo, repo_type="dataset")
                    if f.startswith(src.prefix) and f.endswith(".parquet"))
    out_root = EVAL / "suites" / args.source
    state_path = EVAL / "raw" / f"{args.source}_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state = (json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists()
             else {"done_shards": [], "found": {}})
    # Danh sách bài đổi (thêm bài) thì các shard đã duyệt phải duyệt lại.
    if state.get("ids_hash") != hash_ids(ids):
        state = {"done_shards": [], "found": {}, "ids_hash": hash_ids(ids)}

    fs = HfFileSystem()
    todo = parse_range(args.shards, len(shards))
    for attempt in range(1, MAX_PASSES + 1):
        failed = []
        for i in todo:
            name = shards[i]
            if name in state["done_shards"]:
                continue
            t0 = time.time()
            try:
                got = fetch_shard(fs, src, name, wanted, out_root)
            except Exception as e:
                print(f"  {name}: LỖI {type(e).__name__}: {str(e)[:200]}", flush=True)
                failed.append(i)
                continue
            state["found"].update(got)
            state["done_shards"].append(name)
            state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
            print(f"  [{i + 1}/{len(shards)}] {name}: +{len(got)} bài, {time.time() - t0:.0f}s "
                  f"(tổng {len(state['found'])}/{len(ids)})", flush=True)
        if not failed:
            break
        # Shard lỗi (mạng chập chờn, thiếu RAM tạm thời) được thử lại NGAY trong lượt
        # này — trước đây chúng bị bỏ qua tới lượt chạy sau, và baseline thiếu bài.
        print(f"  lượt {attempt}: {len(failed)} shard lỗi — thử lại sau {RETRY_WAIT}s", flush=True)
        todo = failed
        time.sleep(RETRY_WAIT)
    else:
        print(f"  CÒN {len(failed)} shard lỗi sau {MAX_PASSES} lượt: "
              f"{[shards[i] for i in failed]} — chạy lại script để thử tiếp", flush=True)

    have = {k for k, v in state["found"].items() if v["n_tests"]}
    empty = sorted(set(state["found"]) - have)
    missing = sorted(set(ids) - set(state["found"]))
    print(f"{args.source}: có test cho {len(have)}/{len(ids)} bài; rỗng {len(empty)}; "
          f"không có trong dataset {len(missing)}" + (f" (vd {missing[:8]})" if missing else ""))


def hash_ids(ids: list[str]) -> str:
    import hashlib
    return hashlib.sha256(",".join(sorted(ids)).encode()).hexdigest()[:16]


if __name__ == "__main__":
    main()
