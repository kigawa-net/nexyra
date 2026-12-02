# syntax=docker/dockerfile:1
FROM rust:bookworm AS build
WORKDIR /src
COPY . .
RUN cargo build --release -p nexyra-cli
# 学習済みデモモデル（deploy/model）。シェイクスピアで 2200 ステップ学習した約 1M パラメータ。
FROM debian:bookworm-slim
RUN useradd --system --uid 10001 --create-home nexyra
COPY --from=build /src/target/release/nexyra-cli /usr/local/bin/nexyra
COPY deploy/model /models/nexyra
USER nexyra
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/nexyra"]
CMD ["serve", "--model", "/models/nexyra", "--addr", "0.0.0.0:8080", "--max-tokens", "32"]
