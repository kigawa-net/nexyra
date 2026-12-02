# syntax=docker/dockerfile:1
FROM rust:bookworm AS build
WORKDIR /src
COPY . .
RUN cargo build --release -p nexyra-cli
# 小さなデモモデルをイメージ内で学習する（品質より疎通確認用）。
# 同じコーパスを繰り返して、短文なら応答が返る程度まで学習する。
RUN for i in $(seq 1 40); do cat deploy/corpus.txt; done > /tmp/corpus.txt \
    && mkdir -p /models/nexyra \
    && ./target/release/nexyra-cli train \
        --corpus /tmp/corpus.txt \
        --out /models/nexyra \
        --steps 400 \
        --seq-len 32 \
        --batch 4 \
        --hidden 64 \
        --layers 2 \
        --heads 4 \
        --vocab 512 \
        --lr 0.02 \
        --seed 7

FROM debian:bookworm-slim
RUN useradd --system --uid 10001 --create-home nexyra
COPY --from=build /src/target/release/nexyra-cli /usr/local/bin/nexyra
COPY --from=build /models/nexyra /models/nexyra
USER nexyra
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/nexyra"]
CMD ["serve", "--model", "/models/nexyra", "--addr", "0.0.0.0:8080", "--max-tokens", "32"]
