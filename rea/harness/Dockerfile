FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    xvfb openbox xdotool x11-utils imagemagick xauth strace ltrace tcpdump \
    libgl1 libglib2.0-0 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-image0 \
    libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 \
    libxcb-xkb1 libdbus-1-3 libfontconfig1 libegl1 fonts-dejavu-core ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 probe
USER probe
WORKDIR /home/probe
COPY --chown=probe start-display.sh shot.sh /home/probe/bin/
ENV PATH=/home/probe/bin:$PATH DISPLAY=:99
