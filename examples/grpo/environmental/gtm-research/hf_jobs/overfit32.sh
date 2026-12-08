#!/usr/bin/env bash
# Overfit check: gptoss-20b-gtm-research-lora-ep1-overfit32.yaml as written, 60 steps on 32 tasks, the recipe's own
# layout (2 vLLM servers TP=1 + 2 trainer GPUs) as one h200x2 server job and one h200x2 trainer job.
#   bash overfit32.sh [--dry-run]
# Jobs: 1 x h200x2 servers + 1 x h200x2 trainer ($20.00/h together), 3 h 45 min hard cap each.
# Estimated cost: about $60 (3 h, the Modal estimate of 12 GPU-hours for this run); cap $75.
# Search: the recipe's Linkup Pause, so LINKUP_PAUSE_API_KEY must be set in this shell (the launch stops before
# submitting anything otherwise); 1,920 episodes on 32 tasks, at most about 11,500 credits, far fewer in practice since
# the run's cache answers every repeated call.
# Run train_smoke.sh first: it fails in minutes what this would fail in hours.
set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
parse_common "$@"
[[ ${#REST_ARGS[@]} -eq 0 ]] || die "usage: $0 [--dry-run]"
echo "estimated cost: about \$60, cap \$75 (2 x h200x2, 3 h 45 min)"
train_pair gtm-overfit32 225m examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-overfit32.yaml 2 \
  "${GTM_TRAINER_FLAVOR:-h200x2}"
