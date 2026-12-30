# Grafana Provisioning (Samples)

This folder contains provisioning examples for Grafana so it can auto-load a Prometheus datasource and dashboards at startup.

- Provisioning files:
  - `provisioning/datasources/prometheus.yml`
  - `provisioning/dashboards/dashboards.yml`
- Alert rules: `Docs/Deployment/Monitoring/Alerts`, see its `README.md`. Mount that folder at `/etc/grafana/provisioning/alerting`.

Dashboards to load (copy your dashboard JSON exports into `/var/lib/grafana/dashboards` in your Grafana container/host):
- Keep dashboard JSONs in a mounted folder (for example `Docs/Deployment/Monitoring`), then update `provisioning/dashboards/dashboards.yml` to point at that path.
- This repo provides provisioning scaffolding; dashboard JSON payloads are environment-specific and should be generated/exported from your Grafana setup.

Docker Compose snippet:

```yaml
services:
  grafana:
    image: grafana/grafana:latest
    ports:
      - "3000:3000"
    environment:
      - GF_AUTH_ANONYMOUS_ENABLED=true
      - GF_AUTH_ANONYMOUS_ORG_ROLE=Viewer
    volumes:
      - ./Helper_Scripts/Samples/Grafana/provisioning/datasources:/etc/grafana/provisioning/datasources
      - ./Helper_Scripts/Samples/Grafana/provisioning/dashboards:/etc/grafana/provisioning/dashboards
      - ./Docs/Deployment/Monitoring/Alerts:/etc/grafana/provisioning/alerting
      - ./Docs/Deployment/Monitoring:/var/lib/grafana/dashboards
```

Notes
- The datasource UID is set to `prometheus` in dashboards; change the UID if your datasource differs.
- The dashboards are read directly from `Docs/Deployment/Monitoring` in the example; adapt the mounted path as needed.
 - Annotations: a sample Prometheus-backed Deploys annotation is provisioned from `Helper_Scripts/Samples/Grafana/provisioning/annotations/deploys.yml`. Push a `tldw_deploy_info{version,git_sha}` metric at deploy time to see markers on dashboards.
