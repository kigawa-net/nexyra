# syntax=docker/dockerfile:1
FROM rust:bookworm AS build
WORKDIR /src
COPY . .
RUN cargo build --release -p nexyra-cli
# 小さなデモモデルをイメージ内で学習する（品質より疎通確認用）。
RUN mkdir -p /models/nexyra \
    && ./target/release/nexyra-cli train \
        --corpus deploy/corpus.txt \
        --out /models/nexyra \
        --steps 80 \
        --seq-len 16 \
        --batch 2 \
        --hidden 32 \
        --layers 1 \
        --heads 4 \
        --vocab 256 \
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
