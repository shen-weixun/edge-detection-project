# Universal Edge/Cloud Node Server

Edge and Cloud run the same FastAPI application. The role is selected by
`EDGE_CLOUD_NODE_PROFILE`.

```powershell
docker compose -f node_server/docker-compose.yml up --build
```

The image contains only the node-server runtime dependencies. Edge and Cloud
share the same image; the mounted profile selects the model, capacity and
baseline network values. The containers expose health endpoints on the host:

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
Invoke-RestMethod http://127.0.0.1:8002/health
```

The two nodes expose:

| Node  | URL                       | Profile                           |
| ----- | ------------------------- | --------------------------------- |
| Edge  | `http://localhost:8001` | `buffalo_s`, 2 concurrent tasks |
| Cloud | `http://localhost:8002` | `buffalo_l`, 3 concurrent tasks |

Each node implements `/health`, `/profile`, `/state`, `/metrics`,
`/resources`, `/scenario`, `/reset`, `/register`, and `/login`.

`/resources` is the contract used by the Android scenario drawer. Auto network
values fluctuate around the configured baseline; manual values are clamped by
the API validation layer. The current Docker image models network conditions in
the request timing. Linux `tc/netem` can be added later for wire-level shaping.

## Optional mDNS advertisement

Docker Desktop and some campus Wi-Fi networks do not forward multicast from a
container. Set the host LAN address before starting Compose when mDNS is
available:

```powershell
$env:EDGE_CLOUD_MDNS_ENABLED = "true"
$env:EDGE_CLOUD_ADVERTISE_IP = "192.168.1.20"
$env:EDGE_CLOUD_EDGE_ADVERTISE_PORT = "8001"
$env:EDGE_CLOUD_CLOUD_ADVERTISE_PORT = "8002"
docker compose -f node_server/docker-compose.yml up --build
```

The Android client still accepts fixed URLs as a fallback.

## BlueStacks connection

When Docker Desktop and BlueStacks run on the same Windows computer, the
Android client defaults to:

| Node  | Android URL              |
| ----- | ------------------------ |
| Edge  | `http://10.0.2.2:8001` |
| Cloud | `http://10.0.2.2:8002` |

If BlueStacks uses a different host gateway, or the Android app runs on a
physical phone, enter the Windows LAN IP in the Scenario Control drawer, for
example `http://192.168.1.20:8001` and `http://192.168.1.20:8002`, then press
`SAVE`. Windows Firewall must allow inbound TCP ports 8001 and 8002.

For a different physical computer, keep the same image and profile files, then
change the Docker host address in the Android scenario drawer. The profile's
logical role remains Edge or Cloud even when the physical machine changes.
