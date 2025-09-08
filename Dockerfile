# ---- build stage ----
    FROM rust:1.83 AS build
    WORKDIR /app
    
    # tools for bindgen/llama during build
    RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        clang llvm-dev libclang-dev pkg-config cmake make g++ git \
     && rm -rf /var/lib/apt/lists/*
    
    # copy manifests first to leverage layer caching
    COPY Cargo.toml Cargo.lock ./
    
    # warm cargo cache (dummy main so deps compile without your sources)
    RUN mkdir -p src && echo 'fn main() {}' > src/main.rs
    RUN LIBCLANG_PATH="$(llvm-config --libdir)" cargo build --release --bin server || true
    
    # now copy real sources and build
    RUN rm -rf src
    COPY src ./src
    RUN LIBCLANG_PATH="$(llvm-config --libdir)" cargo build --release --bin server
    
    # ---- runtime stage ----
    FROM debian:bookworm-slim AS runtime
    WORKDIR /app
    
    # minimal runtime libs for C/C++ and TLS
    RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libstdc++6 libgcc-s1 zlib1g ca-certificates \
     && rm -rf /var/lib/apt/lists/*
    
    COPY --from=build /app/target/release/server /app/server
    
    EXPOSE 3000
    ENV RUST_LOG=info
    CMD ["/app/server","--bind","127.0.0.1:3000"]
    