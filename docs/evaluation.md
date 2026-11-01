# Đánh giá theo đồng thuận S+ (TPR/TNR)

Giao thức đánh giá bộ test sinh ra, theo hướng CodeContests+ / CodeContests-O: **không tin
tuyệt đối một oracle nào**. Đáp án của mỗi test do **đa số lời giải đúng (S+)** quyết định.
Lớp dương là *lời giải đúng*:

- **TPR** = tỉ lệ S+ qua mọi test hợp lệ (độ trung thực: bộ test không loại oan lời giải đúng)
- **TNR** = tỉ lệ S− rớt ít nhất một test hợp lệ (độ phân biệt)
- **TNR_hard** = TNR tính trên các S− *đã qua test mẫu của đề*, tức phần bộ test làm thêm được
- **invalid_test_rate** = tỉ lệ test mà các S+ không đạt đa số (thường do input vi phạm ràng buộc)

> Quy ước này NGƯỢC với `pipelines/benchmark.py` (ở đó dương = bắt được lời giải sai).
> Bảng trong paper dùng quy ước ở đây để so trực tiếp với CodeContests+/-O.

## Chạy / dừng

| Việc | Cách làm |
|---|---|
| **Chạy** (hoặc chạy tiếp) | bấm đúp `CHAY.bat`. Script tự bật Docker Desktop, chat2api và tcgen-judge (tạo lại container nếu mount lệch), gọi thử LLM, rồi chạy `run_experiment.py` ở nền |
| **Dừng** | bấm đúp `DUNG.bat`. Script dừng bộ điều phối cùng mọi tiến trình con, rồi tắt tcgen-judge và chat2api |
| Xem tiến độ | `python run_experiment.py --status` |
| Xem log | `Get-Content eval\logs\run_experiment.log -Wait` (mỗi bước có log riêng trong `eval\logs\`) |
| Cấu hình | `eval/experiment.json`: số bài, số tiến trình sinh/chấm, các baseline, các ablation |
| **Chọn pha** | khoá `"phases"` trong `eval/experiment.json`: `["generate"]` → `["fetch"]` → `["eval"]`. Các pha chạy **lần lượt, không chồng nhau**: chạy cả ba cùng lúc trên máy 16 GB sẽ hết RAM. Mặc định là `["generate"]`; xong pha nào thì đổi danh sách rồi chạy CHAY lại |

Mọi bước đều **chạy tiếp được** sau khi bị dừng: pool, shard đã tải, bài đã sinh, và kết quả
thô của từng (bài, bộ test, bài nộp) đều được lưu đệm. Nếu LLM lỗi hạ tầng (token hết hạn,
mất kết nối), pha sinh **dừng hẳn**. Bài đang làm dở không bị ghi nhận là "phương pháp thất
bại" mà sẽ được sinh lại từ đầu ở lần chạy sau.

## Quy trình (run_experiment.py chạy lần lượt)

```mermaid
flowchart LR
  A[select_problems.py<br/>1000 bài phân tầng] --> B[build_pools.py<br/>oracle + pool S+/S− cố định]
  B --> C[run_benchmark.py --manifest<br/>sinh test ours + ablation]
  B --> D[fetch_baselines.py<br/>CC+ 5x, HardTests, CodeContests-O đã công bố]
  B --> E[prepare_suites.py<br/>test mẫu của đề]
  C & D & E --> F[run_consensus_eval.py<br/>chạy pool, bỏ phiếu, lọc S+, TPR/TNR]
  F --> G[eval/report.md, report.json]
```

| Bước | Lệnh chạy tay tương đương | Cần |
|---|---|---|
| 1 | `python select_problems.py --n 1000` | — |
| 2 | `python build_pools.py` | Docker |
| 3 | `python prepare_suites.py` | Docker |
| 4a | `python fetch_baselines.py --source ccplus_5x` (và `hardtests`, `codecontests_o`) | mạng |
| 4b | `python run_benchmark.py --manifest eval/manifest.json --phase generate --out eval/ours` | Docker + LLM |
| 5 | `python run_consensus_eval.py` | Docker |

**Tải baseline:** mỗi shard trên HF chỉ có một row group (CC+ 5x khoảng 10 GB/shard, tổng
382 GB; HardTests khoảng 3 GB/shard, tổng 379 GB; CodeContests-O 1.429 shard train/valid/test,
tổng 325 GB, test cuối = cột `corner_cases`, id lấy từ `name` = "1617_B. Tiêu đề"). Script đọc tuần tự và dừng ngay sau bài
cần lấy cuối cùng trong shard, nhưng với 1000 bài thì vẫn phải kéo qua mạng phần lớn dữ
liệu đó. Bước này chạy song song với pha sinh test. Bài mà CC+ không công bố test sẽ có bộ
rỗng, và được tính đúng như vậy.

Thư mục `../code_paper_archive/` chứa code và kết quả cũ (bench_*, các script baseline cũ,
`đata.xlsx`) không còn dùng trong giao thức này.

## Các quyết định phương pháp (và lý do)

1. **Chọn bài** (`select_problems.py`): bài Codeforces trong Code-Contests-Plus, loại special
   judge (checker đọc `inf`), bài interactive, đề có `<image>`, bài không tách được test mẫu.
   Các bài đã dùng lúc **phát triển pipeline** (28 bài, `config/dev_ids.json`) tự động bị loại để tránh rò rỉ.
   Phân tầng theo độ khó (A…E, F+) × thời kỳ (tam phân vị số contest), dùng seed cố định.
2. **Oracle cho pha sinh** = một S+ C++ (chọn theo seed) tái lập đúng mọi test mẫu. Oracle
   **không** nằm trong pool đánh giá. Đáp án cuối cùng vẫn do đa số S+ quyết định, nên một
   oracle sai không làm sai phép đo.
3. **Pool cố định** 12 S+ / 20 S− mỗi bài, lấy phân tầng theo ngôn ngữ. Pool này dùng
   **nguyên vẹn cho mọi bộ test**, nên so sánh cặp có nghĩa.
4. **Pha sinh không được thấy pool** (`--manifest` cấm `--eval-during-generation`).
   CodeContests-O **có** trong bảng (`codecontests_o`, thêm ngày 15/10/2026) nhưng phải kèm chú
   thích: bộ test của họ được lặp tới khi TPR ≥ 0.95 và TNR ≥ 0.90 trên chính tập lời giải
   CodeContests mà họ dùng để đánh giá ("we utilize the entire pool of verified solutions").
   Pool của ta lấy từ Code-Contests-Plus nên nhiều khả năng **trùng một phần** với tập đó →
   con số của CodeContests-O có lợi thế lạc quan (đã thấy một phần lời giải lúc sinh). Báo cáo
   tách riêng hoặc ghi rõ hạn chế này; không trình bày như so sánh ngang hàng tuyệt đối.
5. **Baseline dùng test ĐÃ CÔNG BỐ**, không sinh lại: con số phải là của đúng bộ test mà paper
   gốc phát hành. `ccplus_5x` là bản CC+ mạnh nhất. Output công bố bị bỏ; mọi bộ dùng chung
   cơ chế bỏ phiếu S+, nên chênh lệch đến từ input chứ không đến từ nguồn đáp án.
6. **Loại bài nộp**: lỗi biên dịch hoặc môi trường → loại khỏi pool (như CodeContests-O).
   S+ trượt test mẫu của đề → loại (môi trường không tái lập được).
7. **Bỏ phiếu**: chỉ các lần chạy thành công được bỏ phiếu. Cụm output lớn nhất phải chiếm
   đa số tuyệt đối và có ít nhất 2 phiếu; nếu không thì test bị coi là không hợp lệ và bị bỏ.
8. **Lọc S+ lệch đa số — lọc chéo** (chế độ `loo`, là chế độ chính): khi đánh giá bộ X, S+
   bị loại nếu lệch đa số trên test mẫu hoặc trên bộ của **họ phương pháp khác** (họ = phần
   tên trước dấu `_`). Lọc trên chính X thì TPR(X) = 1 theo định nghĩa. Báo cáo kèm hai chế độ
   `samples` và `none` để phân tích độ nhạy.
9. **Thống kê**: macro theo bài (giống cách CodeContests-O báo cáo), kèm micro. CI 95% bằng
   bootstrap theo bài. So cặp `ours − baseline` bằng paired bootstrap trên tập bài có đủ cả
   hai bộ.

### Vì sao 1000 bài

Độ lệch chuẩn của TPR/TNR giữa các bài thường cỡ 0.2–0.3, nên với n = 1000 sai số chuẩn
của trung bình macro ≈ 0.25/√1000 ≈ 0.8 điểm %, tức CI 95% khoảng ±1.6 điểm. So *cặp* trên
cùng tập bài còn hẹp hơn nữa. Thế là đủ để khẳng định chênh lệch vài điểm % và để chia nhỏ
theo độ khó (mỗi tầng khoảng 130–200 bài). Sau lọc còn 4.158 bài đủ điều kiện, nên nếu cần
có thể tăng `--n` mà không đổi gì khác. Ước lượng thời gian: chấm khoảng 3–5 ngày trên
i7-8850H (khoảng 32 bài nộp × khoảng 250 test mỗi bài). Hãy đo bằng lượt chạy thử 50 bài.

## Đầu ra

- `eval/runs/<ID>/<bộ>.jsonl`: kết quả thô (trạng thái, digest) của từng bài nộp
- `eval/runs/<ID>/result.json`: đồng thuận từng test, ma trận ô, chỉ số theo 3 chế độ lọc
- `eval/report.md`, `eval/report.json`: bảng tổng hợp, so cặp, chia theo độ khó, đóng góp
  theo chủ đề taxonomy

## Hạn chế đã biết

- Bỏ phiếu so khớp output, nên không áp dụng được cho bài nhiều đáp án (special judge đã bị
  loại, khoảng 21% số bài) — tương tự giới hạn của mọi phép đo dựa trên so khớp.
- Mọi bài đều thuộc contest ≤ 1623 (năm 2021), trước mốc cắt dữ liệu của LLM sinh test, nên
  không loại trừ được nhiễm dữ liệu. Nên báo cáo thêm bảng theo `era`.
- Giới hạn thời gian = 2× đề (`--tl-factor`): S+ Python chậm có thể TLE trên test lớn và
  làm giảm TPR như nhau ở mọi bộ có test lớn. Nên báo cáo cả TPR theo ngôn ngữ nếu reviewer hỏi.
- `ccplus_regen` (CC+ sinh lại tại máy) chỉ dùng để đối chiếu, không đưa vào bảng chính.
