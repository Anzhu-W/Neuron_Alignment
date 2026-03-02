echo "Downloading the HH-RLHF harmless dataset..."

# Harmless TRAIN
mkdir -p datasets/hh_rlhf_harmless/train
wget -P datasets/hh_rlhf_harmless/train \
  https://huggingface.co/datasets/Anthropic/hh-rlhf/resolve/main/harmless-base/train.jsonl.gz
gzip -d datasets/hh_rlhf_harmless/train/train.jsonl.gz

# Harmless TEST
mkdir -p datasets/hh_rlhf_harmless/test
wget -P datasets/hh_rlhf_harmless/test \
  https://huggingface.co/datasets/Anthropic/hh-rlhf/resolve/main/harmless-base/test.jsonl.gz
gzip -d datasets/hh_rlhf_harmless/test/test.jsonl.gz
