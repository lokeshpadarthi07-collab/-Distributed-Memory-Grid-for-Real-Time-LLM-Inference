# Master-Worker Network Architecture (Member 1)

## Overview
The control plane coordinates worker nodes in the Distributed Memory Grid using Python `asyncio` and `grpc.aio`.

## Components
- **`proto/grid.proto`**: Defines the `ControlPlane` gRPC service (`RegisterWorker`, `Heartbeat`, `SyncCluster`) and request/response messages.
- **`src/dmg/network/master_server.py`**: Runs the `grpc.aio` master server, maintains `MasterRegistry` with worker rank/state/memory metadata, and runs a background health monitor.
- **`src/dmg/network/worker_server.py`**: Implements `WorkerNodeClient` to register workers with the master, send periodic heartbeats, and shut down cleanly.
- **`src/dmg/network/sync_manager.py`**: Implements `ClusterSyncManager` for heartbeat timeout detection (`OFFLINE` marking) and named cluster barrier synchronization.
- **`tests/network/test_network.py`**: Verifies multi-worker registration, barrier synchronization, and heartbeat timeout failover.