#!/usr/bin/env bash
# Install nlzy/turing-unlock (full-speed FP16 tensor cores on TU102 / RTX 2080 Ti) and enable it for all cards.
# Run as your normal user from the repo root (make install calls sudo itself):  bash setup/turing_unlock.sh
# Then POWER OFF fully (not a warm reboot) and boot. Check:  journalctl -k -b | grep turing_unlock
# Undo: sudo apt-get remove turing-unlock-dkms turing-unlock-firmware, drop the GRUB option, update-grub.
set -euo pipefail
cd "$(dirname "$0")/../third_party/turing-unlock"
make install                      # apt build-dep, fetch + SHA-256 check NVIDIA inputs, build and install the .debs
if ! grep -q 'turing_unlock.targets=' /etc/default/grub; then
  sudo sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="\(.*\)"/GRUB_CMDLINE_LINUX_DEFAULT="\1 turing_unlock.targets=all"/' /etc/default/grub
fi
grep '^GRUB_CMDLINE_LINUX_DEFAULT' /etc/default/grub
sudo update-grub
echo "Done. Power the machine off completely, then boot."
