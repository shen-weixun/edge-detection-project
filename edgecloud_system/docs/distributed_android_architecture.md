# Android + Dockerized Edge/Cloud Architecture

## Runtime roles

```text
Android phone
  CameraX -> Image Confidence -> selected strategy -> Local/Edge/Cloud
                                      |
                                      +-> DQN/DDQN ONNX only when selected

Edge Docker: FastAPI + buffalo_s + queue/concurrency telemetry
Cloud Docker: FastAPI + buffalo_l + queue/concurrency telemetry
```

The Android client is the policy owner. Fixed, Rule-based, State-based,
DQN, DDQN, and Smart EdgeOffload are selected in the UI; the selected policy
alone chooses the destination node.

## Login timing contract

The client reports the following user-facing fields:

```text
DECISION
TRANSFER TO NODE
NODE COMPUTATION
RETURN FROM NODE
TOTAL
```

The total login timeout is 120 seconds. A low `IMAGE CONFIDENCE` is not a
failure event: at or below 70 the Login and Register controls are disabled and show
`LOW_CONFIDENCE`. Runtime failures use one-line status strings such as
`LOGIN FAILED: TIMEOUT` and `LOGIN FAILED: NODE_UNAVAILABLE`.

## Network scope

The first implementation targets an isolated LAN and HTTP for research/demo
use. mDNS discovery plus manual IP/port fallback belongs in the Android client.
HTTPS, authenticated node access and encrypted biometric storage are required
before production use.
