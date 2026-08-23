# API Gateway Specification & Security

## Architecture
The API Gateway acts as the single reverse-proxy entrypoint for all external mobile and web clients.

## Rate Limiting
- Employs a distributed Token Bucket algorithm implemented in Redis.
- Unauthenticated IP limit: 100 requests per minute with a burst capacity of 20 requests.
- Authenticated user limit: 1000 requests per minute per user ID.
- Rate limit headers returned on all responses: `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Reset`.

## TLS & Cipher Suites
- Edge TLS 1.3 termination with automatic Let's Encrypt renewal.
- Older TLS 1.0 and 1.1 protocols are explicitly rejected with 403 Forbidden.

## CORS Configuration
- Allowed origins: `https://app.company.internal` and `https://admin.company.internal`.
- Allowed methods: GET, POST, PUT, DELETE, OPTIONS.
- Allowed headers: Authorization, Content-Type, X-Request-ID.
