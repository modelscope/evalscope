FROM python:3.11

WORKDIR /opt/loca
RUN git init -q \
    && git fetch --depth=1 https://github.com/hkust-nlp/LOCA-bench.git 8b6fac49d9edd92922593e703b74ea255357c3ec \
    && git checkout -q --detach FETCH_HEAD \
    && bash install.sh

ENV PATH="/root/.local/bin:${PATH}"
WORKDIR /workspace
