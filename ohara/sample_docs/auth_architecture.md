# Authentication Architecture

## Overview
Our microservices use JWT-based authentication with a centralized auth service.

## JWT Flow
1. User sends credentials to /api/auth/login
2. Auth service validates against user database
3. Returns signed JWT with 1-hour expiry
4. Client includes JWT in Authorization header for all subsequent requests
5. Each microservice validates JWT signature using shared public key

## Token Refresh
- Refresh tokens have 7-day expiry
- Stored in HTTP-only cookies
- Rotation: each refresh issues a new refresh token

## Service-to-Service Auth
- Internal services use mTLS
- No JWT needed for internal calls
- Service mesh handles certificate rotation
