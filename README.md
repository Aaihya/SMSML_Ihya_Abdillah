# Customer Churn Prediction – End-to-End MLOps

Final project for Dicoding's *Membangun Sistem Machine Learning* course. It takes a customer churn model for a telco company from experiment to monitored deployment.

## What's inside

| Stage | Folder | What it does |
|---|---|---|
| Experiment & preprocessing | [Eksperimen_SML_Ihya_Abdillah](https://github.com/Aaihya/Eksperimen_SML_Ihya_Abdillah) | Explores the Telco Customer Churn dataset and automates preprocessing with GitHub Actions |
| Model building | `SMSML_Ihya_Abdillah/Membangun_model` | Trains Logistic Regression, Random Forest, and Gradient Boosting baselines plus a tuned model, with every run tracked in MLflow on [DagsHub](https://dagshub.com/Aaihya/SMSML_Ihya_Abdillah) |
| Continuous retraining | [Workflow-CI_Ihya_Abdillah](https://github.com/Aaihya/Workflow-CI_Ihya_Abdillah) | Retrains the model through MLflow Projects on GitHub Actions |
| Serving, monitoring & alerting | `SMSML_Ihya_Abdillah/Monitoring dan Logging` | Serves the model, exports metrics with a Prometheus exporter, and tracks latency, error rate, data drift, and prediction confidence in Grafana dashboards with alerts |

## Tech stack

Python, pandas, scikit-learn, MLflow, DagsHub, GitHub Actions, Prometheus, Grafana

## Author

Muhammad Ihya Abdillah · [LinkedIn](https://www.linkedin.com/in/muhammad-ihya-abdillah-4a6392386/)
