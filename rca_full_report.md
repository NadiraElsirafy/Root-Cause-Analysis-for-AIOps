# Root Cause Analysis Report

**Report ID:** `INC-C8B9D34F`  
**Generated:** 2026-05-09 11:50 UTC  
**System:** AIOps Detection Engine (Lab Work 4)  
**Analyst:** Automated RCA Engine v1.0  

---

## Executive Summary

> An automated root cause analysis was conducted on the anomaly window detected by the Isolation Forest model in Lab Work 3. The analysis determined that **`api/slow?hard=1`** was the primary endpoint responsible for the latency spike incident. The RCA engine reached a confidence score of **99%** based on corroborating evidence across latency, error rate, and endpoint traffic signals.

---

## 1. Incident Overview

| Field              | Value                        |
|--------------------|------------------------------|
| Incident ID        | `INC-C8B9D34F`              |
| Detection Method   | Isolation Forest (Lab Work 3)|
| Start Time         | 2026-03-10 18:26:19 UTC                  |
| End Time           | 2026-03-10 19:04:08 UTC                    |
| Duration           | 0:37:48.146000               |
| Root Cause         | `api/slow?hard=1`                  |
| Primary Signal     | Latency Spike                |
| Confidence Score   | 99%              |

---

## 2. Incident Timeline

```
[NORMAL STATE]      System operates within baseline parameters.
                    Avg latency: 232 ms | Error rate: 14.6%
                    ↓
[ANOMALY START]     18:26:19 — Latency begins climbing.
                    Traffic shifts heavily toward slow endpoints.
                    ↓
[PEAK INCIDENT]     18:45:24 — Maximum degradation.
                    Avg latency: 3578 ms | p95: 7714 ms
                    Error rate surges to 60.4%.
                    ↓
[RECOVERY]          19:04:09 — Traffic redistributes.
                    Latency returns toward baseline. Errors subside.
```

---

## 3. Signal Analysis

| Signal                  | Baseline  | During Anomaly | Change            |
|-------------------------|-----------|----------------|-------------------|
| Avg Latency             |    232 ms |     3578 ms | +1442%            |
| p95 Latency             | —         |     7714 ms | —                 |
| Request Rate            |   1501 req |     1501 req | —                 |
| Error Rate              |   14.6%  |     60.4%  | +45.8 pp         |

The **latency spike** is the primary signal. Average latency increased by **1442%** above the established baseline. This is consistent with requests being routed to slow-path endpoints that block worker threads.

---

## 4. Endpoint Attribution

| Endpoint                     | Traffic % | Avg Latency   | vs. Normal | Error Rate |
|------------------------------|-----------|---------------|------------|------------|
| api/slow?hard=1              |     50.9% |       6532 ms |    130.6× |    100.0% 🔴 **root cause** |
| api/error                    |      9.5% |         58 ms |      1.0× |    100.0% |
| api/normal                   |     20.5% |         39 ms |      1.0× |      0.0% |
| api/slow                     |     19.1% |       1254 ms |      1.0× |      0.0% |

**Finding:** `api/slow?hard=1` contributed the highest combined score of latency inflation × traffic volume, unambiguously identifying it as the root-cause endpoint.

---

## 5. Error Category Analysis

| Category               | Count (Anomaly) | Rate (Anomaly) | Rate (Normal) | Spike   |
|------------------------|-----------------|----------------|---------------|---------|
| TIMEOUT_ERROR        |      764 |     50.9% |      0.0% | 508994004.0× ⚠️ |
| SERVER_ERROR         |      142 |      9.5% |      9.9% |    1.0× |
| NO_ERROR             |      595 |     39.6% |     85.2% |    0.5× |
| DATABASE_ERROR       |        0 |      0.0% |      4.9% |    0.0× |

**Finding:** `TIMEOUT_ERROR` dominates during the anomaly window, consistent with `api/slow?hard=1` blocking request threads for 5–8 seconds each.

---

## 6. Root Cause Identification

**Root Cause Endpoint:** `api/slow?hard=1`

**Mechanism:**
During the anomaly window, traffic was disproportionately routed to `api/slow?hard=1`, which has an inherent processing time of 5,000–8,000 ms per request (vs. a normal baseline of ~50 ms). This caused:

1. **Thread pool starvation** — Long-running requests hold worker threads, preventing new requests from being processed.
2. **Timeout cascade** — Requests waiting in the queue begin timing out, generating `TIMEOUT_ERROR` events.
3. **Apparent error rate spike** — The flood of timeouts elevates the system-wide error rate even for endpoints that are individually healthy.

**Contributing Factors:**
- No circuit-breaker in place to shed load during degradation.
- No per-request timeout configured for the slow-path handler.
- Request routing policy allowed unbounded traffic surge to the slow endpoint.

---

## 7. Recommended Actions

> Implement request timeouts and circuit-breaker for the slow-path handler. Add autoscaling rules triggered by p95 latency > 2000 ms.

**Short-term (< 1 hour):**
- Apply a request timeout of 2,000 ms on `api/slow?hard=1` to shed stuck threads immediately.
- Enable load-shedding / queue depth limits.

**Medium-term (< 1 week):**
- Implement a circuit-breaker (e.g., Hystrix / Resilience4j pattern) with a 5-second half-open window.
- Add autoscaling policy: scale out when p95 latency > 1,500 ms for two consecutive windows.
- Set up PagerDuty alert: `error_rate > 10% for 60s`.

**Long-term (< 1 month):**
- Profile and optimize the `api/slow?hard=1` handler (suspect: synchronous DB call or external API dependency).
- Conduct chaos engineering drills to validate circuit-breaker effectiveness.

---

## 8. Confidence Assessment

| Component          | Contribution | Notes                                          |
|--------------------|-------------|------------------------------------------------|
| Latency Signal     | 40%        | +1442% above baseline — strong indicator |
| Error Rate Signal  | 30%        | Corroborates latency finding                   |
| Endpoint Focus     | 30%        | Top endpoint takes 51% of anomaly traffic    |
| **Overall**        | **99%**     | **High confidence**                            |

---

## 9. Artifacts

| Artifact                | Description                                  |
|-------------------------|----------------------------------------------|
| `rca_engine.py`         | Automated RCA analysis script                |
| `rca_report.json`       | Structured machine-readable RCA output       |
| `incident_timeline.png` | 6-panel incident timeline visualization      |
| `rca_full_report.md`    | This 2-page human-readable RCA report        |
| `logs.json` (Lab 3)     | Source telemetry data (50,000 log entries)   |
| `anomaly_predictions.csv` (Lab 3) | Isolation Forest predictions       |

---

*Report generated automatically by the AIOps RCA Engine — Lab Work 4*  
*Data source: Lab Work 3 ML Anomaly Detection — Isolation Forest*
