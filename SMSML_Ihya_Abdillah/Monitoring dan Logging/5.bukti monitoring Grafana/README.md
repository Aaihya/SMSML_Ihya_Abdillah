# Bukti Monitoring Grafana
Folder ini berisi screenshot dari Grafana Dashboard.

**Dashboard Name: `Ihya Abdillah`**

## 10 Dashboard Panel Screenshots:
1.  `1.monitoring_Ihya_Abdillah_dashboard.png`       — Full dashboard overview
2.  `2.monitoring_latency_panel.png`                 — Inference latency panel
3.  `3.monitoring_request_count_panel.png`            — Request count panel
4.  `4.monitoring_http_error_rate_panel.png`          — HTTP error rate panel
5.  `5.monitoring_cpu_usage_panel.png`                — CPU usage panel
6.  `6.monitoring_memory_usage_panel.png`             — Memory usage panel
7.  `7.monitoring_data_drift_panel.png`               — Data drift panel
8.  `8.monitoring_prediction_distribution_panel.png`  — Prediction distribution panel
9.  `9.monitoring_model_confidence_panel.png`         — Model confidence panel
10. `10.monitoring_feature_missing_rate_panel.png`    — Feature missing rate panel

## Cara Setup Grafana Dashboard:

### Step 1: Install & Start Grafana
```bash
# Windows (download installer dari https://grafana.com/grafana/download)
# Atau via Docker:
docker run -d --name=grafana -p 3000:3000 grafana/grafana-oss
```

### Step 2: Login
- Buka http://localhost:3000
- Default login: admin / admin

### Step 3: Add Prometheus Data Source
1. Sidebar → Configuration → Data Sources → Add data source
2. Pilih "Prometheus"
3. URL: `http://localhost:9090`
4. Click "Save & Test"

### Step 4: Import Dashboard
1. Sidebar → Dashboards → Import
2. Paste JSON dari file `grafana_dashboard.json` (tersedia di folder ini)
3. Atau buat manual dengan 10 panels berikut

### Step 5: Create Dashboard Panels

**Panel 1 — Inference Latency (Time Series)**
```
Query: rate(inference_latency_seconds_sum[5m]) / rate(inference_latency_seconds_count[5m])
Title: Inference Latency (avg)
Unit: seconds
```

**Panel 2 — Request Count (Stat/Counter)**
```
Query: sum(prediction_request_total)
Title: Total Prediction Requests
```

**Panel 3 — HTTP Error Rate (Gauge)**
```
Query: sum(rate(http_error_total[5m])) / sum(rate(prediction_request_total[5m])) * 100
Title: HTTP Error Rate (%)
```

**Panel 4 — CPU Usage (Gauge)**
```
Query: cpu_usage_percent
Title: CPU Usage (%)
Thresholds: 50=yellow, 80=red
```

**Panel 5 — Memory Usage (Gauge)**
```
Query: memory_usage_percent
Title: Memory Usage (%)
Thresholds: 60=yellow, 85=red
```

**Panel 6 — Data Drift Score (Time Series)**
```
Query: data_drift_score
Title: Data Drift Score
Legend: {{feature}}
Thresholds: 0.1=yellow, 0.25=red
```

**Panel 7 — Prediction Distribution (Histogram)**
```
Query: prediction_probability_distribution_bucket
Title: Prediction Probability Distribution
```

**Panel 8 — Model Confidence (Gauge)**
```
Query: model_confidence_score
Title: Model Confidence Score
Thresholds: 0.6=red, 0.8=yellow, 0.9=green
```

**Panel 9 — Feature Missing Rate (Stat)**
```
Query: feature_missing_rate
Title: Feature Missing Rate
Unit: percentunit
```

**Panel 10 — Active Requests (Stat)**
```
Query: active_requests
Title: Active Requests
```

### Step 6: Rename Dashboard
- Settings → General → Name: `Ihya Abdillah`
- Save dashboard

### Step 7: Screenshot
- Ambil screenshot full dashboard dan per-panel
- Simpan di folder ini
