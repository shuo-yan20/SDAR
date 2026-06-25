#!/usr/bin/env bash
set -euo pipefail

export HF_ENDPOINT=https://hf-mirror.com

hf download Qwen/Qwen2.5-3B-Instruct --local-dir /data/models/Qwen/Qwen2.5-3B-Instruct
