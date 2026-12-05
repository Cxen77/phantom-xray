#!/usr/bin/env bash
# Trusted HTTPS for the hub, so phones open the camera page without a security warning.
# Needs mkcert (https://github.com/FiloSottile/mkcert):  macOS: brew install mkcert   Windows: choco install mkcert
#   bash scripts/make_certs.sh            # certificate for localhost + every LAN address of this computer
# Then on each phone, once:  open  https://<hub-ip>:8443/ca.crt  (accept the warning this one time) and install it:
#   iPhone: Settings > General > VPN & Device Management > install, then Settings > General > About >
#           Certificate Trust Settings > turn it on.
#   Android: Settings > Security > Encryption & credentials > Install a certificate > CA certificate.
# The certificate covers the addresses this computer has now; run the script again if they change.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v mkcert >/dev/null || { echo "Install mkcert first (macOS: brew install mkcert)"; exit 1; }
mkcert -install
mkdir -p certs/custom
IPS=$(node -e "const o=require('os').networkInterfaces();console.log(Object.values(o).flat().filter(a=>a&&a.family==='IPv4'&&!a.internal).map(a=>a.address).join(' '))")
# shellcheck disable=SC2086
mkcert -cert-file certs/custom/cert.pem -key-file certs/custom/key.pem localhost 127.0.0.1 $IPS
cp "$(mkcert -CAROOT)/rootCA.pem" certs/custom/rootCA.pem
echo "Done. Restart the hub (node server.js). Phones install the authority once from https://<hub-ip>:8443/ca.crt"
