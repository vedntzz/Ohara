# Database Architecture & Caching

## Overview
Our primary transactional datastore is a managed PostgreSQL 16 cluster with streaming replication.

## Connection Management
- All microservices connect via PgBouncer connection pooler in transaction pooling mode.
- Maximum pool size per service instance: 20 connections.
- Default query timeout: 5000ms to prevent runaway table scans.

## Read Replicas
- Read-heavy analytics and reporting queries must target the replica endpoint `db-ro.internal`.
- Replication lag is monitored via Prometheus with alerts triggered if lag exceeds 500ms.

## Caching Strategy
- Redis 7.2 cluster is used for distributed caching and session tokens.
- Cache invalidation uses Cache-Aside pattern with a strict 300-second default TTL.
- Sensitive user session keys use the prefix `sess:user_id` with 24-hour expiration.
