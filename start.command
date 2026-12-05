#!/bin/bash
# Double-click to start EYE (opens Terminal). Close the window or press Ctrl+C to stop.
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.nvm/versions/node/$(ls $HOME/.nvm/versions/node 2>/dev/null | tail -1)/bin:$PATH"
if ! command -v node >/dev/null 2>&1; then
  echo ""
  echo "  Node.js is not installed. Install the LTS version from https://nodejs.org, then double-click start.command again."
  open "https://nodejs.org"
  read -n 1 -p "  Press any key to close..."
  exit 1
fi
# stop an older EYE server that may still be running (so the new version is used)
OLD=$(lsof -ti tcp:8080 -sTCP:LISTEN 2>/dev/null; lsof -ti tcp:8443 -sTCP:LISTEN 2>/dev/null)
if [ -n "$OLD" ]; then echo "  Stopping the old EYE server..."; kill $OLD 2>/dev/null; sleep 1; fi
if ! command -v ngrok >/dev/null 2>&1; then
  echo "  Tip: for a link that works on any network, install ngrok:  brew install ngrok  then  ngrok config add-authtoken <token>"
fi
(sleep 3 && open "http://localhost:8080") &
node server.js
