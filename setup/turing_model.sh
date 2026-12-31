#!/usr/bin/env bash
# Prepare Qwen4-35B-A3B for the basalt-turing TP2 engine (2x sm_75): download the Unsloth GGUFs and convert them.
# Run from the repo root after building third_party/basalt-turing (see README).  ~43 GB download, ~25 GB output.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/models/qwen4-turing-src"
OUT="$ROOT/models/qwen4-turing"
BT="$ROOT/third_party/basalt-turing"
PY="$BT/.venv/bin/python"
mkdir -p "$SRC" "$OUT/tokenizer"

cd "$SRC"
uv tool run --from huggingface-hub hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
  Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf \
  MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir .
TRUNK="$SRC/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf"
PLE="$SRC/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"
MTP="$SRC/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"

cd "$BT"
# tokenizer: files from the MXFP8 .basalt pack, chat template from the GGUF metadata
"$PY" - "$ROOT/models/Qwen4-35B-A3B-MXFP8.basalt" "$TRUNK" "$OUT/tokenizer" <<'EOF'
import sys
from pathlib import Path
sys.path[:0] = ["tools", "tools/convert"]
from model_file import ModelFile
import basalt_gguf
pack, gguf, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
m = ModelFile(pack)
for n in ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json"):
    (out / n).write_bytes(m.read("tokenizer/" + n))
tpl = basalt_gguf.GGUFReader(gguf).fields["tokenizer.chat_template"].contents()
(out / "chat_template.jinja").write_text(tpl if isinstance(tpl, str) else bytes(tpl).decode())
print("tokenizer ->", out)
EOF
"$PY" tools/tp2_meta_pack.py --tokenizer "$OUT/tokenizer" --name qwen4-35b-a3b-iq4nl-tp2 --sampling-from "$TRUNK" \
  --out "$OUT/tp2-meta.basalt"
"$PY" tools/convert/qwen4_split_native.py --gguf "$TRUNK" --ple-gguf "$PLE" --out "$OUT/split-native-iq4nl-q8ple.gguf"
"$PY" tools/convert/draft_vocab.py --gguf "$TRUNK" --base src/models/qwen4exp/tp2/data/draft_vocab_en.bin --add cjk \
  --out "$OUT/draft_vocab.bin"
"$PY" tools/convert/qwen4_mtp_lr288.py --gguf "$MTP" --out "$OUT/mtp-bf16/rt-lr288-v2" --vocab "$OUT/draft_vocab.bin"
echo "model ready -> $OUT"
