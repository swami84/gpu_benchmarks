#!/usr/bin/env bash
# One-time root setup for the GPU benchmark rig. Run: sudo bash setup/root_setup.sh
# 1. CUDA 13.0 toolkit (matches driver 580 / CUDA 13.0) + build deps for Basalt and gputemps.
# 2. Keeps /usr/local/cuda on 12.8 so existing vLLM/SGLang JIT builds are unaffected.
# 3. Builds gputemps (read-only /dev/mem sensor reader: core, hotspot/junction, VRAM temps).
# 4. Lets the benchmark user run only /usr/local/bin/gputemps via sudo without a password.
# 5. Adds iomem=relaxed to the kernel command line (needs a reboot).
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "run with sudo"; exit 1; }
BENCH_USER="${SUDO_USER:?run via sudo from the benchmark user}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"

apt-get update
apt-get install -y cuda-toolkit-13-0 libpci-dev ninja-build
update-alternatives --set cuda /usr/local/cuda-12.8

make -C "$HERE/third_party/gddr6" CUDA_HOME=/usr/local/cuda-12.8
install -o root -g root -m 755 "$HERE/third_party/gddr6/gputemps" /usr/local/bin/gputemps
echo "$BENCH_USER ALL=(root) NOPASSWD: /usr/local/bin/gputemps" > /etc/sudoers.d/gputemps
chmod 440 /etc/sudoers.d/gputemps
visudo -c

if ! grep -q 'iomem=relaxed' /etc/default/grub; then
  sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="\(.*\)"/GRUB_CMDLINE_LINUX_DEFAULT="\1 iomem=relaxed"/' /etc/default/grub
fi
grep '^GRUB_CMDLINE_LINUX_DEFAULT' /etc/default/grub
update-grub
echo "Done. Reboot to activate iomem=relaxed, then: sudo gputemps --once"
