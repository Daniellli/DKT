"""Make docker/prompt_embedding.safetensors (the text context of DKT).

DKT always uses the prompt "depth" and an empty negative prompt, so the 11 GB
umT5-XXL encoder has only one job: two constant embeddings. This script makes
them once with the repository's own WanTextEncoder class, one block at a time
on the CPU. The weights are the 8-bit (Q8_0) copy of the same encoder; only the
blocks and the few used rows of the token table are downloaded (4.9 GB).
A few tensors are compared with the original bfloat16 file.

Usage: python docker/make_prompt_embedding.py <work directory>
(which must hold the tokenizer folder google/umt5-xxl of Wan-AI/Wan2.1-T2V-1.3B
as umt5-xxl).
"""
import json
import os
import pickletools
import struct
import sys
import time

import gguf
import numpy as np
import requests
import torch
from safetensors.torch import save_file

from dkt.models.wan_video_text_encoder import T5LayerNorm, T5SelfAttention
from dkt.prompters.wan_prompter import HuggingfaceTokenizer

HUB = "https://huggingface.co/"
GGUF = HUB + "city96/umt5-xxl-encoder-gguf/resolve/main/umt5-xxl-encoder-Q8_0.gguf"
GGUF_SIZE = 6043068256
ORIGINAL = HUB + "Wan-AI/Wan2.1-T2V-1.3B/resolve/main/models_t5_umt5-xxl-enc-bf16.pth"
NAMES = {"norm1.weight": "attn_norm", "attn.q.weight": "attn_q", "attn.k.weight": "attn_k",
         "attn.v.weight": "attn_v", "attn.o.weight": "attn_o", "norm2.weight": "ffn_norm",
         "ffn.gate.0.weight": "ffn_gate", "ffn.fc1.weight": "ffn_up", "ffn.fc2.weight": "ffn_down",
         "pos_embedding.embedding.weight": "attn_rel_b"}


def fetch(url, start, size):
    """Read a byte range with retries; a short answer is an error."""
    done = b""
    for _ in range(20):
        span = {"Range": f"bytes={start + len(done)}-{start + size - 1}"}
        try:
            with requests.get(url, headers=span, stream=True, timeout=60) as answer:
                answer.raise_for_status()
                if answer.status_code != 206:
                    raise RuntimeError("the server ignores byte ranges")
                for part in answer.iter_content(1 << 20):
                    done += part
        except requests.RequestException as error:
            print("retry:", type(error).__name__, flush=True)
            time.sleep(5)
        if len(done) == size:
            return done
    raise RuntimeError(f"incomplete range {start}+{size} of {url}")


def fill(path, start, size, ledger):
    """Copy one byte range of the GGUF file into the sparse local file."""
    key = f"{start}+{size}"
    if key in ledger["done"]:
        return
    step = 64 << 20
    with open(path, "r+b") as f:
        for at in range(start, start + size, step):
            data = fetch(GGUF, at, min(step, start + size - at))
            f.seek(at)
            f.write(data)
            ledger["bytes"] += len(data)
    ledger["done"].append(key)
    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump(ledger, f)


def weights(tensor):
    return torch.from_numpy(np.array(gguf.dequantize(tensor.data, tensor.tensor_type), dtype=np.float32))


def original_index():
    """Offsets of the tensors in the original .pth file (an uncompressed zip)."""
    size = 11361920418
    tail = fetch(ORIGINAL, size - 65536, 65536)
    end = tail.rfind(b"PK\x06\x06")
    if end >= 0:
        entries, cd_size, cd_at = struct.unpack("<QQQ", tail[end + 32:end + 56])
    else:
        end = tail.rfind(b"PK\x05\x06")
        entries, cd_size, cd_at = struct.unpack("<HII", tail[end + 10:end + 20])
    table, at, files = fetch(ORIGINAL, cd_at, cd_size), 0, {}
    for _ in range(entries):
        n, extra, comment = struct.unpack("<HHH", table[at + 28:at + 34])
        length, offset = struct.unpack("<I", table[at + 24:at + 28])[0], struct.unpack("<I", table[at + 42:at + 46])[0]
        name = table[at + 46:at + 46 + n].decode()
        e, stop = at + 46 + n, at + 46 + n + extra
        while e < stop:
            tag, width = struct.unpack("<HH", table[e:e + 4])
            if tag == 1:
                values = list(struct.unpack(f"<{width // 8}Q", table[e + 4:e + 4 + width // 8 * 8]))
                if length == 0xFFFFFFFF:
                    length = values.pop(0)
                    if struct.unpack("<I", table[at + 20:at + 24])[0] == 0xFFFFFFFF:
                        values.pop(0)
                if offset == 0xFFFFFFFF:
                    offset = values.pop(0)
            e += 4 + width
        files[name] = (offset, length)
        at = stop + comment
    return files


def original_tensors(files):
    """Pair the names in data.pkl with storage files, without unpickling."""
    def body(name, start=0, size=None):
        offset, length = files[name]
        n, extra = struct.unpack("<HH", fetch(ORIGINAL, offset + 26, 4))
        return fetch(ORIGINAL, offset + 30 + n + extra + start, size or length)

    pkl = next(n for n in files if n.endswith("data.pkl"))
    strings = [arg for op, arg, _ in pickletools.genops(body(pkl)) if isinstance(arg, str)]
    pairs, name = {}, None
    for s in strings:
        if s.endswith(".weight"):
            name = s
        elif s.isdigit() and name:
            pairs[name] = pkl.replace("data.pkl", "data/") + s
            name = None
    return pairs, body


def main():
    work = sys.argv[1]
    os.makedirs(work, exist_ok=True)
    path = os.path.join(work, "umt5-q8-sparse.gguf")
    ledger = {"bytes": 0, "done": []}
    if os.path.exists(path + ".json"):
        with open(path + ".json", encoding="utf-8") as f:
            ledger = json.load(f)
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.truncate(GGUF_SIZE)
    fill(path, 0, 48 << 20, ledger)
    tensors = {t.name: t for t in gguf.GGUFReader(path).tensors}
    print(len(tensors), "tensors; token table:", tensors["token_embd.weight"].shape)

    tokenizer = HuggingfaceTokenizer(os.path.join(work, "umt5-xxl"), seq_len=512, clean="whitespace")
    ids = {}
    for prompt in ("depth", ""):
        row, mask = tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids[prompt] = row[0, :int(mask.sum())].tolist()
    print("token ids:", ids)

    table = tensors["token_embd.weight"]
    row_bytes = table.n_bytes // int(table.shape[1])
    used = sorted({i for row in ids.values() for i in row})
    for i in used:
        fill(path, int(table.data_offset) + i * row_bytes, row_bytes, ledger)
    rest = [t for n, t in tensors.items() if n != "token_embd.weight"]
    for k, t in enumerate(rest):
        fill(path, int(t.data_offset), int(t.n_bytes), ledger)
        if k % 40 == 0:
            print(f"fetched {k}/{len(rest)}, {ledger['bytes'] / 1e9:.2f} GB", flush=True)

    # Check the copy against the original weights.
    pairs, body = original_tensors(original_index())
    for name, start, rows in [("blocks.0.attn.q.weight", 0, 64), ("blocks.11.ffn.gate.0.weight", 0, 64),
                              ("blocks.11.ffn.fc1.weight", 0, 64), ("blocks.23.ffn.fc2.weight", 0, 64),
                              ("blocks.23.pos_embedding.embedding.weight", 0, 32),
                              ("token_embedding.weight", used[-1], 1)]:
        if name.startswith("blocks"):
            _, b, key = name.split(".", 2)
            mine = weights(tensors[f"enc.blk.{b}.{NAMES[key]}.weight"])[start:start + rows]
        else:
            data = np.array(table.data[start:start + rows])
            mine = torch.from_numpy(gguf.dequantize(data, table.tensor_type).astype(np.float32))
        width = mine.shape[1] * 2
        raw = np.frombuffer(body(pairs[name], start * width, rows * width), dtype=np.uint16)
        true = torch.from_numpy((raw.astype(np.uint32) << 16).view(np.float32).copy()).view_as(mine)
        print(f"check {name}: relative difference {float((mine - true).norm() / true.norm()):.5f}")

    out = {}
    with torch.no_grad():
        states = {}
        for prompt, row in ids.items():
            data = np.stack([np.array(table.data[i]) for i in row])
            states[prompt] = torch.from_numpy(
                gguf.dequantize(data, table.tensor_type).astype(np.float32))[None]
        for b in range(24):
            block = T5SelfAttention(4096, 4096, 10240, 64, 32, shared_pos=False)
            block.load_state_dict({k: weights(tensors[f"enc.blk.{b}.{v}.weight"]) for k, v in NAMES.items()})
            block.eval()
            states = {p: block(x) for p, x in states.items()}
        norm = T5LayerNorm(4096)
        norm.load_state_dict({"weight": weights(tensors["enc.output_norm.weight"])})
        for prompt, x in states.items():
            out[prompt or "empty"] = norm(x)[0].to(torch.bfloat16).contiguous()
            print(repr(prompt), tuple(x.shape), "norm", float(norm(x).norm()))
    target = os.environ.get("EMBEDDING_OUT", os.path.join(work, "prompt_embedding.safetensors"))
    save_file(out, target)
    print("saved", target)


if __name__ == "__main__":
    main()
