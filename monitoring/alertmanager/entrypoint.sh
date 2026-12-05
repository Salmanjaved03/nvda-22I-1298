#!/bin/sh
set -eu

TEMPLATE="/etc/alertmanager/alertmanager.yml.tmpl"
OUT="/tmp/alertmanager.yml"

if [ -n "${SLACK_WEBHOOK_URL:-}" ]; then
    SAFE_URL=$(printf '%s' "$SLACK_WEBHOOK_URL" | sed 's/[&|\\]/\\&/g')
    sed "s|__SLACK_WEBHOOK_URL__|${SAFE_URL}|g" "$TEMPLATE" > "$OUT"
    echo "Alertmanager configured with SLACK_WEBHOOK_URL from environment."
else
    cat <<'EOF' > "$OUT"
global:
  resolve_timeout: 5m

route:
  receiver: "local-null-sink"
  group_by: ["alertname"]
  group_wait: 5s
  group_interval: 10s
  repeat_interval: 1h

receivers:
  - name: "local-null-sink"
    webhook_configs:
      - url: "http://127.0.0.1:5001/alert-sink"
        send_resolved: true
EOF
    echo "WARNING: SLACK_WEBHOOK_URL is empty; Alertmanager running with local fallback receiver."
fi

exec /bin/alertmanager --config.file="$OUT" --storage.path=/alertmanager
