# Testcase Gen

Sinh và đánh giá bộ kiểm thử cho bài lập trình thi đấu bằng LLM. Pipeline phân tích
đề, lập kế hoạch, sinh generator/validator C++ dùng testlib, chạy oracle và đánh giá
bộ test bằng đồng thuận của nhiều lời giải. Máy chấm chạy trong Docker.

## Yêu cầu

- Linux hoặc Windows, Python **3.11+**.
- Docker Engine trên Linux hoặc Docker Desktop dùng **Linux containers** trên Windows.
- Một LLM server cung cấp API tương thích OpenAI `POST /v1/chat/completions`.
- Dữ liệu Code-Contests-Plus theo định dạng Hugging Face `save_to_disk`: các shard
  `data*.arrow`, `dataset_info.json`, `state.json` đặt ở thư mục repo. Dữ liệu lớn
  không được lưu trong Git. Có thể truyền `--dataset /path/to/dataset` cho các script
  hỗ trợ tùy chọn này; xem `--help` của từng lệnh.

Host chỉ cần Python và Docker; compiler C/C++, Java, Python và testlib nằm trong
image máy chấm. Build image và tải baseline cần mạng.

## Cài đặt và chạy nhanh

Các lệnh dưới đây chạy từ thư mục chứa `manage.py`.

### Linux

```bash
python3 manage.py setup --dev
# Chỉnh .env hoặc config/llm.toml cho đúng server và tên model.
bash scripts/run.sh judge-up
bash scripts/run.sh doctor
bash scripts/run.sh llm-check
bash scripts/run.sh test -q
bash scripts/run.sh experiment --status
```

Ý nghĩa từng bước, theo thứ tự chạy:

| Lệnh / thao tác | Thực hiện việc gì? | Khi nào cần chạy? |
| --- | --- | --- |
| `python3 manage.py setup --dev` | Tạo môi trường Python riêng trong `.venv`, cài thư viện chạy chương trình và thư viện kiểm thử; tạo `.env` từ mẫu nếu chưa có. `--dev` cài thêm pytest để chạy bước `test`. | Lần đầu cài repo hoặc khi cần cập nhật dependency. Cần mạng để tải thư viện. |
| Chỉnh `.env` hoặc `config/llm.toml` | Đặt endpoint, tên model và API key của LLM server đang phục vụ. Đây là thao tác sửa file, không phải lệnh shell. | Trước khi kiểm tra LLM hoặc khi đổi model/server. Xem mục **Đổi LLM tự host** bên dưới. |
| `bash scripts/run.sh judge-up` | Build Docker image máy chấm; tạo container nếu chưa có hoặc bật container đã có; chạy self-test để kiểm tra máy chấm. | Sau khi bật Docker và trước khi sinh/chấm test. Lệnh này build lại image mỗi lần được gọi, có tận dụng Docker cache. |
| `bash scripts/run.sh doctor` | Kiểm tra thư viện Python, đọc cấu hình LLM, in số shard dữ liệu và kiểm tra container máy chấm sẵn sàng. | Sau cài đặt hoặc khi cần chẩn đoán môi trường. Lệnh không gửi request tới LLM và không kiểm tra tính đầy đủ của dataset. |
| `bash scripts/run.sh llm-check` | Gửi hai request thật tới model đã cấu hình: một request văn bản và một request JSON; kiểm tra khả năng nhận phản hồi và parse JSON. | Sau khi LLM server đã chạy, hoặc sau mỗi lần đổi cấu hình LLM. Lệnh có sử dụng tài nguyên của server. |
| `bash scripts/run.sh test -q` | Chạy bộ unit test. `-q` là chế độ xuất kết quả ngắn gọn của pytest; lỗi vẫn được hiển thị. | Sau cài đặt hoặc thay đổi mã nguồn. Không cần LLM thật hay Docker đang chạy. |
| `bash scripts/run.sh experiment --status` | In tiến độ thực nghiệm hiện có; tạo `eval/experiment.json` với giá trị mặc định nếu file chưa tồn tại. `--status` chỉ xem trạng thái, không bắt đầu sinh hoặc chấm test. | Trước khi chạy để có file cấu hình, hoặc trong quá trình chạy để xem tiến độ. |

`bash scripts/run.sh` là phần gọi launcher: nó chọn Python trong `.venv` và chuyển
command phía sau cho `manage.py`. Các bước trên cài đặt và kiểm tra môi trường;
để **bắt đầu thực nghiệm**, chỉnh `eval/experiment.json` rồi chạy
`bash scripts/run.sh experiment` như giải thích trong mục **Chạy thực nghiệm**.

Nếu Python thiếu `venv`, cài gói venv tương ứng với bản Python của hệ điều hành.
Không cần activate môi trường: script tự chọn `.venv/bin/python`.

### Windows PowerShell

```powershell
python manage.py setup --dev
# Chỉnh .env hoặc config/llm.toml.
.\scripts\run.ps1 judge-up
.\scripts\run.ps1 doctor
.\scripts\run.ps1 llm-check
.\scripts\run.ps1 test -q
.\scripts\run.ps1 experiment --status
```

Các bước trên có cùng tác dụng và thứ tự với bảng Linux:

- `python manage.py setup --dev`: dùng Python trên Windows để tạo `.venv`, cài
  dependency cùng pytest và tạo `.env` nếu chưa có.
- `.\scripts\run.ps1 judge-up`: build, bật và tự kiểm tra máy chấm Docker.
- `.\scripts\run.ps1 doctor`: kiểm tra môi trường, cấu hình, số shard và máy chấm.
- `.\scripts\run.ps1 llm-check`: kiểm tra LLM bằng hai request thật, text và JSON.
- `.\scripts\run.ps1 test -q`: chạy unit test với kết quả ngắn gọn.
- `.\scripts\run.ps1 experiment --status`: chỉ xem tiến độ và tạo file cấu hình
  mặc định nếu thiếu; bỏ `--status` để bắt đầu thực nghiệm sau khi đã chỉnh cấu hình.

`.\scripts\run.ps1` tự chọn `.venv\Scripts\python.exe` rồi chuyển command cho
`manage.py`, nên không cần activate môi trường thủ công.

Nếu policy của máy chặn PowerShell script, gọi trực tiếp
`.\.venv\Scripts\python.exe manage.py <command>`. Mọi lệnh đều có thể gọi bằng
`python manage.py` trong môi trường đã cài dependency.

`setup` tạo `.venv`, cài dependency và sao chép `.env.example` sang `.env` nếu chưa
có. Bỏ `--dev` nếu không cần pytest. `judge-up` build image, tạo hoặc khởi động
container máy chấm và chạy self-test. Nó không khởi động LLM server.

## Đổi LLM tự host

Các profile nằm trong [`config/llm.toml`](config/llm.toml):

| Profile | URL mặc định | Cấu hình model |
| --- | --- | --- |
| `local` | `http://localhost:8000/v1` | Thay `local-model` bằng tên server công bố |
| `vllm` | `http://localhost:8000/v1` | Tên model hoặc served model alias |
| `ollama` | `http://localhost:11434/v1` | Model đã tải, ví dụ `qwen2.5-coder:7b` |
| `llamacpp` | `http://localhost:8080/v1` | Tên hoặc alias của model đang phục vụ |

Chọn profile trong `.env`:

```dotenv
LLM_PROFILE=ollama
LLM_API_KEY=local
```

Hoặc chọn cho một lần chạy, đặt `--profile` **trước** tên command:

```bash
bash scripts/run.sh --profile ollama llm-check
bash scripts/run.sh --profile vllm generate --help
```

- `--profile ollama llm-check`: chọn profile `ollama` cho lần gọi này rồi kiểm tra
  text và JSON trên server đó; không sửa lựa chọn profile đã lưu trong `.env`.
- `--profile vllm generate --help`: chọn profile `vllm` và hiển thị các tùy chọn
  của bước sinh test; `--help` không gọi LLM và không sinh test.

Với server trên máy khác hoặc model khác, ghi đè trong `.env`:

```dotenv
LLM_PROFILE=local
LLM_BASE_URL=http://192.168.1.10:8000/v1
LLM_MODEL=my-served-model
LLM_API_KEY=local
LLM_JSON_MODE=false
LLM_TIMEOUT=120
LLM_MAX_ATTEMPTS=4
LLM_MAX_TOKENS=8192
```

Thứ tự ưu tiên: **biến môi trường của tiến trình → `.env` → profile**. Vì vậy,
`LLM_MODEL`/`LLM_BASE_URL` đã đặt trong `.env` vẫn ghi đè khi chọn profile khác;
bỏ hai biến này nếu muốn mỗi profile dùng model và endpoint riêng.
Biến cũ `OPENAI_BASE_URL`, `OPENAI_API_KEY` vẫn được hỗ trợ khi chưa đặt biến `LLM_*`
tương ứng. Cấu hình được đọc khi khởi động; khởi động lại tiến trình để áp dụng đổi mới.

`LLM_JSON_MODE=false` bỏ tham số `response_format` cho server không hỗ trợ JSON
mode; prompt vẫn yêu cầu JSON và client vẫn parse kết quả. Không tự chuyển model
khi gặp lỗi. Lỗi xác thực hoặc model không tồn tại trả lỗi ngay; lỗi 429, kết nối,
timeout và 5xx được thử lại hữu hạn. `LLM_TIMEOUT` áp dụng cho mỗi request.

Tham số riêng của server có thể đặt qua `LLM_EXTRA_BODY` dạng JSON object hoặc
`extra_body` trong profile. Ví dụ server có hỗ trợ tắt thinking:

```dotenv
LLM_EXTRA_BODY={"chat_template_kwargs":{"enable_thinking":false}}
```

Chỉ dùng tham số mà server hỗ trợ. `llm-check` gửi hai request thật (text và JSON).
API tương thích OpenAI của [vLLM](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/)
và [Ollama](https://docs.ollama.com/api/openai-compatibility) là các ví dụ backend.

## Chạy thực nghiệm

```bash
# Xem toàn bộ lệnh và tùy chọn của các bước.
python manage.py --help
python manage.py select --help
python manage.py generate --help
python manage.py evaluate --help

# Chạy bộ điều phối ở foreground; Ctrl+C để dừng.
python manage.py experiment
python manage.py experiment --status
```

Ý nghĩa từng lệnh:

| Lệnh | Ý nghĩa |
| --- | --- |
| `python manage.py --help` | Liệt kê các command của launcher và cách chọn profile LLM. Không chạy pipeline. |
| `python manage.py select --help` | Xem tùy chọn chọn bài, như số lượng bài, dataset và file danh sách đầu ra. Không chọn bài ngay. |
| `python manage.py generate --help` | Xem tùy chọn sinh test, như manifest, giới hạn số bài, workers và thư mục kết quả. Không sinh test ngay. |
| `python manage.py evaluate --help` | Xem tùy chọn đánh giá các bộ test và xuất báo cáo. Không bắt đầu chấm. |
| `python manage.py experiment` | Bắt đầu hoặc tiếp tục thực nghiệm theo `eval/experiment.json`: chuẩn bị bài, pool, test mẫu rồi chạy các phase đã chọn. Tiến trình chạy ngay trong terminal hiện tại và ghi log dưới `eval/logs/`. |
| `python manage.py experiment --status` | Xem tiến độ của các bước, không bắt đầu thực nghiệm. Nếu thiếu file cấu hình, tạo file mặc định để có thể chỉnh trước khi chạy. |

Ở mục này, `python` phải là Python trong môi trường đã cài dependency. Trên Linux
có thể thay `python manage.py` bằng `bash scripts/run.sh`; trên Windows thay bằng
`.\scripts\run.ps1` để tự dùng `.venv`.

Lần đầu, bộ điều phối tạo `eval/experiment.json`. Đọc và chỉnh file này trước khi
chạy lượt lớn: mặc định là **1000 bài**, 2 generation workers, phase `generate`.
`--status` tạo cấu hình nếu chưa có và chỉ xem tiến độ. Các phase có thể chọn là
`generate`, `fetch`, `eval`. Trạng thái và log được lưu dưới `eval/`; bộ điều phối
hỗ trợ tiếp tục khi chạy lại. Dùng thư mục output khác khi so sánh model để tránh
resume nhầm kết quả cũ.

Để sinh ít bài theo manifest đã chuẩn bị:

```bash
python manage.py generate --manifest eval/manifest.json --limit 1 \
  --workers 1 --phase generate --out eval/ours_trial
```

Lệnh trên sinh thử bộ test cho tối đa một bài, với các tham số:

| Thành phần | Ý nghĩa |
| --- | --- |
| `generate` | Gọi bước sinh bộ kiểm thử (`run_benchmark.py`). Cần LLM và máy chấm hoạt động. |
| `--manifest eval/manifest.json` | Đọc danh sách bài và oracle đã được chuẩn bị từ bước tạo pool. File này phải tồn tại trước khi chạy. |
| `--limit 1` | Giới hạn lượt chạy ở tối đa một bài sau các bước lọc của pipeline. |
| `--workers 1` | Chỉ dùng một worker để xử lý bài, phù hợp cho lượt thử ít tài nguyên. |
| `--phase generate` | Chỉ chạy pha sinh; việc gọi oracle/validator vẫn cần máy chấm. Pha đánh giá toàn bộ pool được chạy riêng. |
| `--out eval/ours_trial` | Lưu kết quả vào thư mục thử nghiệm `eval/ours_trial`. Dùng thư mục riêng giúp phân biệt với kết quả chính. |

Dấu `\` ở cuối dòng trong ví dụ là cú pháp nối dòng của Bash. Khi dùng PowerShell,
viết toàn bộ lệnh trên một dòng hoặc dùng dấu nối dòng của PowerShell.

Các bước riêng: `select` chọn bài, `pools` tạo pool lời giải, `samples` chuẩn bị test
mẫu, `fetch` tải baseline, `generate` sinh test, `evaluate` chấm và xuất báo cáo,
`prune` rút gọn bộ test. Tham số sau command được chuyển nguyên vẹn tới script gốc.
Chi tiết giao thức và các chỉ số: [`docs/evaluation.md`](docs/evaluation.md).

Trên Linux, có thể dùng `tmux` hoặc công cụ quản lý tiến trình của máy để chạy lâu.
Các file `CHAY*.bat`, `DUNG.bat` và `scripts/chay*.ps1` là launcher Windows cũ có
cấu hình dịch vụ riêng; sử dụng `manage.py`/`run.sh`/`run.ps1` cho luồng mới.

## Cấu trúc

```text
manage.py                 CLI chung cho Linux và Windows
config/llm.toml           Profile endpoint/model
pipelines/config.py      Nạp và kiểm tra cấu hình
pipelines/llm.py          LLM client, retry, JSON, cache, token usage
pipelines/               Phân tích, lập kế hoạch, sinh, chạy và đánh giá
prompts/                 Prompt template
docker/                  Dockerfile và runner máy chấm
scripts/run.sh           Launcher Bash
scripts/run.ps1          Launcher PowerShell
tests/                   Kiểm thử logic và LLM qua HTTP giả lập
eval/                    Manifest, pool, test, log và báo cáo
```

## Kiểm thử và vận hành

```bash
python manage.py test -q
python manage.py judge-stop
```

- `python manage.py test -q`: chạy unit test bằng Python hiện tại, xuất kết quả
  ngắn gọn. Nếu báo thiếu pytest, cài dependency bằng `setup --dev` và dùng Python
  trong `.venv` hoặc launcher tương ứng với hệ điều hành.
- `python manage.py judge-stop`: dừng container máy chấm có tên trong
  `TCGEN_JUDGE_CONTAINER` (mặc định `tcgen-judge`). Container được giữ lại để bật
  bằng `judge-up` ở lần sau. Chạy khi các tác vụ sinh/chấm đã kết thúc; lệnh chỉ
  dừng máy chấm, không dừng LLM server hay tiến trình thực nghiệm.

Unit test không cần GPU, LLM thật hay Docker. Chạy lệnh kiểm thử thủ công trên
Linux hoặc Windows sau khi thay đổi mã nguồn. Self-test máy chấm chạy riêng khi
`judge-up`.

`PIPELINE_CACHE=1` bật cache cho request JSON; khóa gồm endpoint, model, prompt và
tham số sinh để tránh dùng phản hồi của model khác. Mặc định cache tắt. Token usage
được ghi theo từng bài khi pipeline bật usage log.

Container chỉ mount `eval/` ở chế độ đọc và tắt mạng lúc chấm. Có thể đổi tên bằng
`TCGEN_JUDGE_CONTAINER`. Nếu thêm thư mục qua `TCGEN_EXTRA_MOUNT=host:container`,
cần tạo lại container với mount tương ứng; `judge-up` giữ container đã tồn tại.
Không commit `.env`, dữ liệu lớn, cache hoặc kết quả chạy. Không có API key thật
trong cấu hình mẫu.

`.gitignore` bỏ qua toàn bộ thư mục `eval/`, gồm log, bộ test, pool, báo cáo,
file cấu hình thực nghiệm cục bộ và các thư mục backup, bất kể định dạng file.
Tài liệu giao thức nằm ở `docs/evaluation.md`; danh sách bài loại khỏi tập đánh
giá là cấu hình cố định trong `config/dev_ids.json`.
Các file `*.log`, log xoay vòng `*.log.*` và `*.pid` cũng được bỏ qua ở mọi thư mục.
File đã được Git theo dõi từ trước vẫn cần bỏ khỏi Git index thì quy tắc ignore
mới có hiệu lực; dữ liệu trên đĩa có thể được giữ nguyên.

Dependency được giới hạn theo khoảng phiên bản trong `requirements*.txt`; đây
chưa phải lockfile. Với thực nghiệm cần tái lập chính xác, lưu `pip freeze`, model,
cấu hình server và commit mã nguồn cùng kết quả.
