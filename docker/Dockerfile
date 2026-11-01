# Máy chấm cục bộ — thay thế Judge0.
#
# Vì sao tự dựng: máy chấm PTIT trả HTTP 500 thân rỗng lúc quá tải, chặn
# cpu_time_limit <= 15s và memory <= 512000 KB, và mỗi test là một vòng khứ hồi
# HTTP. Container này bỏ hết ba ràng buộc đó: không giới hạn thời gian ngoài thứ
# ta tự đặt, không mạng, và BIÊN DỊCH MỘT LẦN rồi chạy N input trong cùng một lời
# gọi — nhanh hơn hẳn và không bao giờ 500.
#
# Dùng:
#   docker build -t tcgen-judge ./docker
#   docker run -d --name tcgen-judge --network none --memory 4g tcgen-judge
#   (chạy MỘT lần; sau đó local_judge.py gọi vào bằng `docker exec`)

# Ubuntu 20.04 (GCC 9.4, glibc 2.31) — KHÔNG phải 22.04.
#
# Đây là lựa chọn về TÍNH TRUNG THỰC với máy chấm gốc, không phải tuỳ tiện.
# Codeforces và Judge0 CE chạy GCC 9 / glibc 2.31. Trên 22.04 (glibc 2.35),
# <bits/stdc++.h> kéo theo signal.h -> bits/sigstksz.h -> unistd.h, nên bài nộp
# nào khai báo biến toàn cục trùng tên hàm POSIX (`write`, `time`, `link`, `y1`...)
# sẽ LỖI BIÊN DỊCH dù đã AC trên Codeforces. Đo được: oracle của 1043_C chết vì
# `bool write[N]`. Những bài đó bị loại khỏi ma trận và làm hụt dữ liệu một cách
# âm thầm, nên phải khớp nền cũ thay vì chạy nền mới nhất.
FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive

# g++/gcc cho C/C++, JDK cho Java, python3 cho generator/validator và cho runner.
# wget/ca-certificates chỉ cần lúc build để lấy testlib.
# python2 KHÔNG phải thứ thừa: Code-Contests-Plus có rất nhiều bài nộp Python 2
# (đo trên 1029_C: 12/50 lời giải đúng lấy mẫu là py2). Thiếu nó thì toàn bộ bài
# py2 lỗi cú pháp, trượt cổng test mẫu và bị loại khỏi ma trận nhầm lẫn — mất
# ~1/4 dữ liệu mà không có gì báo động.
RUN apt-get update && apt-get install -y --no-install-recommends \
        g++ \
        gcc \
        openjdk-17-jdk-headless \
        python3 \
        python3-pip \
        python2 \
        wget \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# testlib.h — thư viện chuẩn để viết generator/validator/checker kiểu Codeforces.
# Đặt ở /opt/testlib và thêm vào include path để `#include "testlib.h"` chạy thẳng.
RUN mkdir -p /opt/testlib \
    && wget -qO /opt/testlib/testlib.h \
       https://raw.githubusercontent.com/MikeMirzayanov/testlib/master/testlib.h

ENV CPLUS_INCLUDE_PATH=/opt/testlib
ENV C_INCLUDE_PATH=/opt/testlib

# Thư viện Python hay dùng trong generator (đồ thị, số lớn, phân phối ngẫu nhiên).
# Ubuntu 20.04 mang Python 3.8, nên phải dùng bản CUỐI CÙNG còn hỗ trợ 3.8:
# networkx 2.8.8 và numpy 1.24.4. Ghim bản mới hơn sẽ hỏng ngay ở bước build.
RUN pip3 install --no-cache-dir \
        networkx==2.8.8 \
        numpy==1.24.4

COPY runner.py /opt/runner/runner.py
RUN chmod +x /opt/runner/runner.py

# Nơi biên dịch và chạy. tmpfs sẽ nhanh hơn nhưng để thư mục thường cho đơn giản.
RUN mkdir -p /work && chmod 777 /work
WORKDIR /work

# Container sống mãi để `docker exec` gọi vào; không chạy service nào cả.
CMD ["sleep", "infinity"]
