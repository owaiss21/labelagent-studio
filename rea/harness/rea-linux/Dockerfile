# Linux host for REA (its Ghidra provider only analyzes ELF on Linux). Official sources only; versions pinned.
FROM eclipse-temurin:21-jdk
ARG NODE_VERSION=24.14.1
ARG REA_VERSION=6.5.0
ARG GHIDRA_TAG=Ghidra_12.1.4_build
ARG GHIDRA_ZIP=ghidra_12.1.4_PUBLIC_20260921.zip
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates xz-utils unzip python3 python3-pip git binutils && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-x64.tar.xz | tar -xJ -C /usr/local --strip-components=1
RUN npm install -g rea-agents@${REA_VERSION} --ignore-scripts --no-audit --no-fund
RUN curl -fsSL -o /tmp/g.zip https://github.com/NationalSecurityAgency/ghidra/releases/download/${GHIDRA_TAG}/${GHIDRA_ZIP} \
 && unzip -q /tmp/g.zip -d /opt && rm /tmp/g.zip && mv /opt/ghidra_* /opt/ghidra
ENV GHIDRA_INSTALL_DIR=/opt/ghidra
WORKDIR /work
