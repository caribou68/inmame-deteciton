# Base Image: Ubuntu 22.04
FROM ubuntu:22.04

# Set non-interactive frontend for package installations
ENV DEBIAN_FRONTEND=noninteractive

# Set up Japanese locale and timezone
RUN apt-get update && \
    apt-get install -y locales && \
    localedef -f UTF-8 -i ja_JP ja_JP.UTF-8 && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

ENV LANG ja_JP.UTF-8
ENV LANGUAGE ja_JP:ja
ENV LC_ALL ja_JP.UTF-8
ENV TZ JST-9
ENV TERM xterm

# Install system dependencies in a single layer
# - python3, pip: Python environment
# - git: Version control
# - build-essential & dev libs: For building Python packages from source
# - libgl1-mesa-glx: For GUI forwarding from the container
# - wget, xz-utils: For downloading ffmpeg
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    python3-pip \
    python3-venv \
    build-essential \
    wget && \
    rm -rf /var/lib/apt/lists/*

# Make python3 the default python
# RUN ln -s /usr/bin/python3 /usr/bin/python

# Set up the working directory
WORKDIR /workspace

# Install Python dependencies
COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir --upgrade pip && \
    python3 -m pip install --no-cache-dir -r requirements.txt && \
    python3 -m pip install wandb

RUN pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu

RUN echo 'export HF_HOME="/workspace/.cache/huggingface/hub/"' >> ~/.bashrc

# Default command to start a bash shell
CMD ["/bin/bash"]