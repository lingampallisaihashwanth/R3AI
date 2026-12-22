# R3AI System & Hardened Safety Architecture

## 1. Closed-Loop Control & Safety Supervision Dataflow

```mermaid
flowchart LR
    CTRL["SineWaveController (500 Hz Reference + FF)"] --> MUX["Single-Writer Actuator Mux"]
    REC["RecoveryManager (SAFE_HOLD / VALIDATING / FAULT_LATCHED)"] -->|"Highest Priority (is_holding)"| MUX
    MUX -->|"ctrl (clamped +/-2.25 rad)"| SIM["MuJoCo Arm Physics (500 Hz)"]
    DIST["Controlled Disturbances (Shoulder + Elbow)"] -->|"qfrc_applied"| SIM
    SIM -->|"Pre-mj_step State + Action"| TRACE["TraceRecorder (50 Hz JSONL + Meta)"]
    SIM -->|"50 Hz Telemetry (q, qd, obs_ts)"| DIV["DivergenceMonitor (NORMAL / WARNING / CRITICAL)"]
    DIV -->|"Events + Freshness + DivergenceState"| REC
    OP["Operator / Test Reset Event"] -->|"Explicit Reset (request_reset)"| REC
```

## 2. Hardened Recovery & Latch State Machine

```mermaid
stateDiagram-v2
    [*] --> NORMAL
    NORMAL --> SAFE_HOLD : CRITICAL fault (below latch count)
    NORMAL --> FAULT_LATCHED : CRITICAL fault (latch enabled / count reached)
    SAFE_HOLD --> VALIDATING : min hold & stable checks met
    SAFE_HOLD --> FAULT_LATCHED : Repeated CRITICAL escalates
    VALIDATING --> NORMAL : required_stable_samples passed
    VALIDATING --> SAFE_HOLD : Instability or WARNING/CRITICAL
    FAULT_LATCHED --> FAULT_LATCHED : Any auto update OR unsafe/stale/CRITICAL reset (REJECTED)
    FAULT_LATCHED --> VALIDATING : Valid explicit reset (extra samples needed)
    FAULT_LATCHED --> NORMAL : Valid explicit reset after settled stability
```
