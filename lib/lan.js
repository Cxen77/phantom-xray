// Which of this computer's addresses can a phone reach? Virtual network cards (VirtualBox, VMware, Hyper-V/WSL, Docker, VPN)
// look like real ones but lead nowhere, so they go last: the first address is the one in the QR code.
'use strict';

const VIRTUAL_MAC = /^(0a:00:27|08:00:27|00:50:56|00:0c:29|00:05:69|00:15:5d|02:42)/i;
const VIRTUAL_NAME = /virtual|vmware|vbox|vethernet|hyper-v|wsl|docker|^br-|^veth|virbr|tailscale|zerotier|wireguard|^utun|^tun|^tap|vpn/i;

function lanIPs(interfaces) {
  const out = [];
  for (const [name, list] of Object.entries(interfaces))
    for (const a of list || []) {
      if ((a.family !== 'IPv4' && a.family !== 4) || a.internal || /^169\.254\./.test(a.address)) continue;
      const virtual = VIRTUAL_NAME.test(name) || VIRTUAL_MAC.test(a.mac || '');
      const score = virtual ? 9 : /wi-?fi|wlan|^wl/i.test(name) ? 0 : /^(en|eth|ethernet)/i.test(name) ? 1 : 2;
      out.push({ name, ip: a.address, score });
    }
  return out.sort((a, b) => a.score - b.score).map(({ name, ip, score }) => ({ name, ip, virtual: score === 9 }));
}

module.exports = { lanIPs };
