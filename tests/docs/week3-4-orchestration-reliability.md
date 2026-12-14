# Member 1: Orchestration, Scheduling & Fault-Tolerance Report (Weeks 3–4)

## 1. Architecture Summary
- **Master Registry & gRPC Control Plane (`src/dmg/network/master_server.py`)**: Tracks worker metadata (`worker_id`, `host`, `port`, `rank`, `world_size`, `available_memory_bytes`, `state`, `reconnect_count`, `active_task_id`), handles worker re-registration/recovery, and exposes `get_active_shard_targets()` mapped to `WorkerShardTarget`.
- **Health & Barrier Synchronization (`src/dmg/network/sync_manager.py`)**: Monitors worker heartbeats, transitions unresponsive workers to `FAILED`, supports `DISCONNECTED` state tracking, and coordinates named cluster barriers (`SyncCluster`).
- **Task Scheduler & Failover (`src/dmg/network/task_scheduler.py`)**: Assigns tasks across `ACTIVE` workers by available memory and rank, marks active workers `BUSY`, releases workers to `ACTIVE` upon completion, and reassigns in-flight tasks when a worker fails or disconnects.

## 2. Worker Lifecycle States
- `ACTIVE`: Healthy and eligible to accept new tasks.
- `BUSY`: Healthy and actively executing one or more assigned tasks.
- `FAILED`: Heartbeat timeout or failure detected; excluded from new task assignment and eligible for task reassignment.
- `DISCONNECTED`: Cleanly disconnected from the cluster; can recover back to `ACTIVE` upon re-registration.

## 3. Verification & Fault-Tolerance Results
- **Multi-Worker Registration, Barrier Sync & Timeout Failover**: Verified via `test_registration_sync_and_timeout_failover` in `tests/network/test_network.py`.
- **Task Assignment & Failure Reassignment**: Verified via `test_task_scheduling_and_reassignment_on_failure` (`worker-a` -> `worker-b` failover with attempt tracking and worker state release).
- **Disconnect Recovery & Concurrent Scheduling**: Verified via `test_reconnection_recovery_and_concurrent_scheduling` (`node-2` disconnect + re-register with `reconnect_count=1` and concurrent task dispatch across 3 workers).
