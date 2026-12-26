#!/bin/bash
# Weights (6.4 GB) and TransPhy3D sequences (3.5 GB) from Hugging Face.
# Usage: docker/fetch_data.sh <data directory>     (resumable: run it again)
# SET_TEST and SET_PARAM choose other sequences. All 28 of parametric_train/test:
#   SET_PARAM="$(echo {1..24} {26..29})" docker/fetch_data.sh <data directory>
set -euo pipefail
data=${1:?usage: docker/fetch_data.sh <data directory>}
hub=https://huggingface.co
set_test=${SET_TEST:-"0826_0001 0826_0013 0826_0025 0826_0037 0826_0050 0826_0062 0826_0074 0826_0086 0826_0099 0827_table_with_robot_0000 0827_table_with_robot_0015 0827_table_with_robot_0031"}
set_param=${SET_PARAM:-"1 3 6 8 10 13 16 18 21 23 27 29"}

get() {
  [ -s "$2" ] && return
  mkdir -p "$(dirname "$2")"
  for _ in 1 2 3 4 5 6 7 8; do
    if curl -fsSL -C - --speed-limit 20000 --speed-time 60 --max-time 3000 -o "$2.part" "$1"; then
      mv "$2.part" "$2"; echo "ok $2"; return
    fi
    sleep 10
  done
  echo "failed: $1" >&2; exit 1
}

ckpt=$data/checkpoints
get $hub/Daniellesry/DKT-Depth-1-3B-v1.1/resolve/2eba65d88a703eaf7c7f79bd96c97293276f2423/TransPhy3D_cleargrasp_HISS_DREDS_1.3B_depth_70K_lora.safetensors \
  "$ckpt/Daniellesry/DKT-Depth-1-3B-v1.1/TransPhy3D_cleargrasp_HISS_DREDS_1.3B_depth_70K_lora.safetensors"
get $hub/alibaba-pai/Wan2.1-Fun-1.3B-Control/resolve/main/diffusion_pytorch_model.safetensors \
  "$ckpt/alibaba-pai/Wan2.1-Fun-1.3B-Control/diffusion_pytorch_model.safetensors"
get $hub/Wan-AI/Wan2.1-T2V-1.3B/resolve/main/Wan2.1_VAE.pth "$ckpt/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"
for f in special_tokens_map.json spiece.model tokenizer.json tokenizer_config.json; do
  get "$hub/Wan-AI/Wan2.1-T2V-1.3B/resolve/main/google/umt5-xxl/$f" "$ckpt/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/$f"
done

rev=$hub/datasets/Daniellesry/TransPhy3D/resolve/3b023eb84592efd3de63d40f7738fb4f9b3768f7
for name in $set_test; do
  get "$rev/test/${name}_materials.000000.tar" "$data/transphy3d/test/$name.tar"
done
for i in $set_param; do
  get "$rev/parametric_train/test/${i}_materials.000000.tar" "$data/transphy3d/parametric/$i.tar"
done
get https://media.githubusercontent.com/media/Daniellli/DKT/main/examples/1.mp4 "$data/examples/1.mp4"
mkdir -p "$data/out"
echo "all files are in $data"
