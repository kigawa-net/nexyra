FROM rust:bookworm AS build
WORKDIR /src
COPY . .
RUN cargo build --release -p nexyra-cli
# 学習済みデモモデル Nexyra Kotova（deploy/model）。
FROM debian:bookworm-slim
# Vulkan ローダ。NVIDIA ドライバ本体と ICD は nvidia runtime が注入する
# （NVIDIA_DRIVER_CAPABILITIES に graphics が必要。マニフェスト側で指定）。
RUN apt-get update -qq && apt-get install -y -q --no-install-recommends libvulkan1 libx11-6 libxext6 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --system --uid 10001 --create-home nexyra
COPY --from=build /src/target/release/nexyra-cli /usr/local/bin/nexyra
COPY deploy/model /models/nexyra
USER nexyra
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/nexyra"]
CMD ["serve", "--model", "/models/nexyra", "--addr", "0.0.0.0:8080", "--max-tokens", "32"]
