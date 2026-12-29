#!/usr/bin/env bash
# Connect a VM to the mathnet server:  deploy/add-vm.sh LOGIN@VM [ssh options]
# Needs: a VM with systemd, an ssh client and glibc 2.35 or newer; a LOGIN that is
# root or has sudo without a password. Safe to run again, e.g. to update mathnet.
set -euo pipefail
[ $# -ge 1 ] || { sed -n '2,4p' "$0"; exit 1; }
vm=$1; shift
host=${MATHNET_HOST:-overgeared5.orch.run}
key=${MATHNET_KEY:-$HOME/.ssh/mathnet_tunnel}
here=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

cp "$here/target/release/mathnet" "$tmp/mathnet"
cp "$key" "$tmp/key"
ssh-keygen -F "$host" | grep -v '^#' > "$tmp/known_hosts"
token=$(ssh -o BatchMode=yes "root@$host" cat /var/lib/mathnet/network.mnet.token)

cat > "$tmp/mathnet-tunnel.service" <<X
[Unit]
Description=Tunnel to the mathnet server
Wants=network-online.target
After=network-online.target
StartLimitIntervalSec=0

[Service]
ExecStart=/usr/bin/ssh -N -i /etc/mathnet/key -L 127.0.0.1:7117:127.0.0.1:7117 -o IdentitiesOnly=yes -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=yes -o UserKnownHostsFile=/etc/mathnet/known_hosts mathnet-tunnel@$host
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
X
cat > "$tmp/mathnet.sh" <<X
export MATHNET=tcp://127.0.0.1:7117
export MATHNET_TOKEN=$token
export MATHNET_AGENT=\${MATHNET_AGENT:-\$(uname -n)}
X
cat > "$tmp/install.sh" <<'X'
set -eu
cd "$(dirname "$0")"
install -d -m 755 /etc/mathnet
install -m 600 key known_hosts /etc/mathnet/
install -m 755 mathnet /usr/local/bin/mathnet
install -m 644 mathnet.sh /etc/profile.d/mathnet.sh
install -m 644 mathnet-tunnel.service /etc/systemd/system/mathnet-tunnel.service
systemctl daemon-reload
systemctl enable -q mathnet-tunnel
systemctl restart mathnet-tunnel
. ./mathnet.sh
for _ in $(seq 20); do mathnet list >/dev/null 2>&1 && { echo "connected as $MATHNET_AGENT"; exit 0; }; sleep 1; done
mathnet list; systemctl status --no-pager mathnet-tunnel; exit 1
X
# the token and key only ever exist in a private folder on the VM
tar -C "$tmp" -cz . | ssh "$@" "$vm" 'd=$(mktemp -d) && tar -C "$d" -xz && { if [ "$(id -u)" = 0 ]; then sh "$d/install.sh"; else sudo -n sh "$d/install.sh"; fi; s=$?; rm -rf "$d"; exit $s; }'
