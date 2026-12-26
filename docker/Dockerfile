FROM debian:trixie-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc-riscv64-linux-gnu \
    libc6-dev-riscv64-cross \
    python3 \
    python3-numpy \
    python3-yaml \
    qemu-user \
    && rm -rf /var/lib/apt/lists/*

COPY . /opt/amebench
ENV PYTHONPATH=/opt/amebench
WORKDIR /opt/amebench
ENTRYPOINT ["python3", "-m", "amebench"]
CMD ["--help"]
