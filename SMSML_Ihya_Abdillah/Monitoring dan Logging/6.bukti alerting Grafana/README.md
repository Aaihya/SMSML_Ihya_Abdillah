# Bukti Alerting Grafana
Folder ini berisi screenshot Grafana alerting rules dan notifikasi.

## Required Screenshots:
1. `1.rules_latency_alert.png`                  — Alert rule for high latency
2. `2.notifikasi_latency_slack_or_email.png`     — Notification when latency fires
3. `3.rules_error_rate_alert.png`                — Alert rule for high error rate
4. `4.notifikasi_error_rate_slack_or_email.png`  — Notification when error rate fires
5. `5.rules_cpu_usage_alert.png`                 — Alert rule for high CPU
6. `6.notifikasi_cpu_usage_slack_or_email.png`   — Notification when CPU fires

## Step-by-Step Grafana Alerting Setup:

### Step 1: Create Contact Point (Notification Channel)
1. Grafana → Alerting → Contact points → Add contact point
2. Name: `SMSML_Notifications`
3. Integration: pilih **Email** atau **Webhook**

**Untuk Email:**
- Addresses: `your-email@example.com`

**Untuk Webhook (Discord/Slack):**
- URL: `https://hooks.slack.com/services/YOUR/WEBHOOK/URL`

### Step 2: Create Alert Rules

#### Alert Rule 1: High Latency
```
Name: High Inference Latency
Folder: SMSML_Alerts
Group: performance
Condition: 
  WHEN avg() OF query(
    rate(inference_latency_seconds_sum[5m]) / rate(inference_latency_seconds_count[5m])
  ) IS ABOVE 1.0
For: 2m
Labels: severity=warning
Annotations: 
  summary: Inference latency above 1 second
  description: Average inference latency is {{ $value }}s
```

#### Alert Rule 2: High Error Rate
```
Name: High HTTP Error Rate
Folder: SMSML_Alerts
Group: reliability
Condition:
  WHEN avg() OF query(
    sum(rate(http_error_total[5m])) / sum(rate(prediction_request_total[5m])) * 100
  ) IS ABOVE 5.0
For: 3m
Labels: severity=critical
Annotations:
  summary: HTTP error rate above 5%
  description: Error rate is {{ $value }}%
```

#### Alert Rule 3: High CPU Usage
```
Name: High CPU Usage
Folder: SMSML_Alerts
Group: system
Condition:
  WHEN avg() OF query(cpu_usage_percent) IS ABOVE 80.0
For: 5m
Labels: severity=warning
Annotations:
  summary: CPU usage above 80%
  description: CPU usage is {{ $value }}%
```

### Step 3: Create Notification Policy
1. Grafana → Alerting → Notification policies
2. Default contact point: `SMSML_Notifications`
3. Group by: `alertname`
4. Group wait: 30s
5. Group interval: 5m
6. Repeat interval: 4h

### Step 4: Test & Screenshot
1. Trigger alerts by sending many requests or simulating errors
2. Screenshot each alert rule configuration
3. Screenshot the notification received (email/webhook)
4. Save in this folder with filenames above

## Alert Rules JSON (for Import):

### grafana_alert_rules.json
See the companion JSON file in this folder.
