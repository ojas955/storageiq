# A real Linux environment for demonstrating and recording StorageIQ.
#
# The point is that the kernel interfaces this project is built on - /proc/mounts,
# per-mount atime policy, the APT cache, inotify - only exist on Linux. Recording
# the demo on a developer's macOS laptop would show `doctor` correctly reporting
# that every one of them is inactive, which is honest and useless.
#
# Debian rather than Alpine because /var/cache/apt/archives is one of the
# findings being demonstrated, and musl/apk would not exercise that path.
FROM python:3.11-slim-bookworm

# Docker's base images install a hook that deletes every .deb straight after
# use, which is right for image size and wrong here: the accumulating package
# cache is precisely the reclaimable space this tool is built to find. Removing
# the hook makes the container behave like an ordinary Debian install.
RUN rm -f /etc/apt/apt.conf.d/docker-clean \
    && echo 'Binary::apt::APT::Keep-Downloaded-Packages "true";' > /etc/apt/apt.conf.d/keep-cache

RUN apt-get update && apt-get install -y --no-install-recommends \
        zstd file less procps ca-certificates

WORKDIR /app
COPY requirements.txt pyproject.toml README.md ./
COPY storageiq ./storageiq
COPY scripts ./scripts

# Keep pip's cache too - it is another finding the demo shows.
RUN pip install --disable-pip-version-check numpy scikit-learn fastapi uvicorn httpx rich Pillow \
    && pip install --disable-pip-version-check -e .

ENV TERM=xterm-256color
ENV FORCE_COLOR=1
ENV COLUMNS=108
CMD ["/bin/bash"]
