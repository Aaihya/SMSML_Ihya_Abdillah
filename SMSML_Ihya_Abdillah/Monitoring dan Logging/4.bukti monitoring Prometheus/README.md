# Bukti Monitoring Prometheus
Folder ini berisi screenshot dari Prometheus UI (http://localhost:9090).

## 10 Metric Screenshots yang Dibutuhkan:
1. `1.monitoring_latency.png`             — inference_latency_seconds
2. `2.monitoring_request_count.png`       — prediction_request_total
3. `3.monitoring_http_error_rate.png`     — http_error_total
4. `4.monitoring_cpu_usage.png`           — cpu_usage_percent
5. `5.monitoring_memory_usage.png`        — memory_usage_percent
6. `6.monitoring_data_drift.png`          — data_drift_score
7. `7.monitoring_prediction_distribution.png` — prediction_probability_distribution
8. `8.monitoring_model_confidence.png`    — model_confidence_score
9. `9.monitoring_feature_missing_rate.png` — feature_missing_rate
10. `10.monitoring_active_requests.png`   — active_requests

## Cara Mengambil Screenshot:
1. Buka Prometheus UI: http://localhost:9090
2. Di tab "Graph", ketik nama metric (misal: `inference_latency_seconds_bucket`)
3. Klik "Execute" dan switch ke tab "Graph"
4. Screenshot graph yang muncul
5. Simpan dengan nama file sesuai di atas
