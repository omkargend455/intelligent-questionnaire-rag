# Deployment Guide

This document describes the production AWS EC2 deployment of **Intelligent Questionnaire RAG** (**frontend** runtime commit `5f09a46e78c7fbe1e28bcd8f5d43af935e37ffe2`; **backend** runtime commit `8d29171f435baa65821602b9bf65b3b970b75a40` — unchanged, not rebuilt during Phase F.4).

- **Live Demo URL:** https://intelligent-questionnaire.duckdns.org *(open-access public demonstration — no Basic Auth required on public HTTPS)*
- **Repository Path on EC2:** `/home/ubuntu/intelligent-questionnaire-rag`
- **Compose Project Name:** `intelligent-questionnaire-rag`

---

## 1. Infrastructure Overview

| Component | Configuration |
|---|---|
| Cloud / Region | AWS EC2, `ap-south-1` (Mumbai) |
| Instance Type | `m7i-flex.large` (2 vCPU, 8 GiB RAM / ~7.6 GiB usable) |
| Storage | 30 GB `gp3` root volume (`29G` formatted) + 2 GiB swap file |
| Operating System | Ubuntu 24.04 LTS |
| Container Runtime | Docker + Docker Compose v2 |
| Reverse Proxy | Nginx `1.24.0` (official Ubuntu repository) |
| DNS | DuckDNS (`intelligent-questionnaire.duckdns.org` → EC2 public IPv4) |
| TLS Certificates | Let's Encrypt via Certbot `2.9.0` (`certbot.timer` + deploy hook) |
| Auth Utility (optional / rollback) | `apache2-utils` (`htpasswd`, bcrypt; Apache server **not** installed; retained for loopback proxy and rollback) |

> **Dynamic Public IP Note:** No Elastic IP is allocated. If the EC2 instance is stopped and started, AWS may assign a new public IPv4 address. Update the DuckDNS `A` record to the new IPv4 address before accessing HTTPS or renewing certificates, and update your AWS security group SSH rule if your administrator IP changes.

---

## 2. Docker Compose Services (`compose.yaml`)

Both containers run as unprivileged non-root user `appuser` (`uid/gid 10001`), drop all Linux capabilities (`cap_drop: [ALL]`), enforce `no-new-privileges:true`, bind strictly to `127.0.0.1`, use `json-file` log rotation (`10m` max size, `3` files), and communicate over the internal bridge network `rag_internal`.

| Service | Image Tag | Host Binding | Memory Limit / Resv / Swap | PIDs | Health Check |
|---|---|---|---|---|---|
| `backend` | `intelligent-questionnaire-rag-backend:local` | `127.0.0.1:8000:8000` | `4g` / `1g` / `5g` | `256` | `GET /health/ready` (`15s` interval) |
| `frontend` | `intelligent-questionnaire-rag-frontend:local` | `127.0.0.1:8501:8501` | `1536m` / `256m` / `2g` | `128` | `GET /_stcore/health` (`15s` interval) |

### Persistent vs Temporary Storage

| Path / Volume | Type | Service | Persistence |
|---|---|---|---|
| `intelligent_questionnaire_rag_hf_cache` (`/cache/huggingface`) | Named Docker volume | `backend` | Persistent across recreates (HuggingFace / SentenceTransformers / PyTorch caches) |
| `./vector_store` (`/app/vector_store`, `10001:10001`) | Host bind mount | `backend` | Persistent (unused/empty when `SESSION_MODE_ENABLED=true`) |
| `/app/session_store` | Container filesystem | `backend` | **Ephemeral** — cleared on container recreation or restart |
| `./evaluation/reports` (`/app/evaluation/reports:ro`) | Read-only bind mount | `frontend` | Persistent (page hidden in session mode) |

---

## 3. Environment Configuration

Copy `.env.production.example` to `/home/ubuntu/intelligent-questionnaire-rag/.env` with restrictive permissions (`chmod 600 .env`). Never commit `.env` or expose real secret values.

Key production settings:
- `ENVIRONMENT=production`, `API_AUTH_ENABLED=true`, `API_DOCS_ENABLED=false`
- `API_KEY=<strong-random-key>` (forwarded as `API_KEY` to backend and `BACKEND_API_KEY` to frontend)
- `GEMINI_API_KEY=<gemini-api-key>` (backend only — **never** passed to frontend)
- `SESSION_MODE_ENABLED=true` (both backend and frontend must match; frontend fails closed otherwise)
- `MAX_UPLOAD_SIZE_BYTES=15728640` (15 MiB backend limit)
- `STREAMLIT_SERVER_MAX_UPLOAD_SIZE=15` (15 MiB frontend uploader limit — **keep synchronized** with `MAX_UPLOAD_SIZE_BYTES`)
- `RATE_LIMIT_ENABLED=true`, `MAX_CONCURRENT_EXPENSIVE_OPS=2`, `MAX_CONCURRENT_OPS_PER_SESSION=1`
- `SESSION_IDLE_TIMEOUT_SECONDS=3600`, `SESSION_MAX_LIFETIME_SECONDS=14400`, `SESSION_CLEANUP_INTERVAL_SECONDS=300`

---

## 4. Nginx Reverse Proxy & Access Control

Nginx proxies **only** the Streamlit frontend (`http://127.0.0.1:8501`). FastAPI (`127.0.0.1:8000`) is never exposed through Nginx.

### Configuration Files
- `/etc/nginx/conf.d/00-questionnaire-rag-http.conf` — Shared HTTP-context definitions:
  - `server_tokens off;`
  - `privacy_safe` access log format (omits query strings, raw request paths, credentials, cookies, `Authorization`, and bodies)
  - Rate/connection limit zones:
    - Application / WebSocket / media / uploads / health: `10r/s` (`burst=30`), `20` concurrent connections per IP
    - Static assets (`location /static/`): `100r/s` (`burst=200 nodelay`), `64` concurrent connections per IP (prevents HTTP `429` bursts during cold-cache browser loads)
- `/etc/nginx/sites-available/questionnaire-rag-https`:
  - **Public HTTP (`:80`)**: Serves `/.well-known/acme-challenge/` unauthenticated for Certbot; returns `301` redirect to `https://intelligent-questionnaire.duckdns.org$request_uri` for all other paths. Never proxies app traffic over HTTP.
  - **Public HTTPS (`:443`)**: TLS 1.2 & TLS 1.3 only, HSTS `max-age=300` (without `includeSubDomains`/`preload`), `client_max_body_size 50m`, `proxy_read_timeout 600s` (inactivity timeout between reads, not an absolute WebSocket lifetime), HTTP/1.1 WebSocket headers (`Upgrade`/`Connection`), `error_log ... crit`.
  - **Open-access setting (`auth_basic off;`)**: Public HTTPS serves the demonstration without Basic Auth. `/etc/nginx/.htpasswd` (`640 root:www-data`, bcrypt) is retained for emergency rollback or optional restricted-access mode (`auth_basic` + `auth_basic_user_file /etc/nginx/.htpasswd`).
  - **Header sanitization**: Clears upstream `Authorization ""` so client authorization headers never reach Streamlit; overwrites `X-Forwarded-For` with `$remote_addr`.
  - **Explicit blocks**: `/api/` and hidden files (`location ~ /\.`) return `404` (note: `location /static/` intentionally omits `^~` so the dotfile regex continues to take precedence).
- **Private localhost listener (`127.0.0.1:80`)**: Retains HTTP Basic Auth for local verification.

---

## 5. Let's Encrypt HTTPS & Renewal Hook

- Certificate hostname: `intelligent-questionnaire.duckdns.org`
- Renewal config: `/etc/letsencrypt/renewal/intelligent-questionnaire.duckdns.org.conf`
- Renewal timer: `certbot.timer` (systemd)
- Persistent deploy hook: `/etc/letsencrypt/renewal-hooks/deploy/10-nginx-reload.sh` (runs `nginx -t` before reloading Nginx)
- Validation status: `certbot renew --dry-run` succeeded; **an actual scheduled production renewal has not yet occurred**.

---

## 6. Host Security Hardening

### AWS Security Group
- TCP `22` (SSH): Restricted strictly to the administrator's current public IPv4 (`<admin-ipv4>/32`).
- TCP `80` (HTTP): `0.0.0.0/0` (ACME HTTP-01 + redirect to HTTPS only).
- TCP `443` (HTTPS): `0.0.0.0/0` (open-access public demo; backend API/session auth remains enforced internally).
- TCP `8000` and `8501`: **No inbound rules** (closed externally).

### UFW Firewall
Active with IPv4 and IPv6 protection enabled:
- Default policy: `deny (incoming)`, `allow (outgoing)`.
- Allowed rules: `22/tcp`, `80/tcp`, `443/tcp` (IP restrictions for SSH are enforced at the AWS security group because administrator ISP IPs are dynamic).
- Ports `8000` and `8501` are **not** opened in UFW and bind strictly to `127.0.0.1`.

### SSH Hardening (`/etc/ssh/sshd_config.d/00-hardening.conf`)
Named `00-hardening.conf` so OpenSSH first-match precedence overrides cloud-init defaults:

```conf
PermitRootLogin no
PasswordAuthentication no
KbdInteractiveAuthentication no
PubkeyAuthentication yes
MaxAuthTries 3
LoginGraceTime 30
AllowTcpForwarding local
X11Forwarding no
ClientAliveInterval 300
ClientAliveCountMax 2
AllowUsers ubuntu
```

---

## 7. Deployment & Update Procedures

All commands below run on the **remote Ubuntu EC2 host** unless noted.

### Standard Verification Before Any Update
```bash
cd /home/ubuntu/intelligent-questionnaire-rag
git status -s
git rev-parse HEAD
docker compose ps
sha256sum .env > /tmp/env.sha256.pre
```

### Frontend-Only Deployment (Zero Backend Downtime)
Use when changes touch only `frontend/` or frontend environment variables in `compose.yaml`. Active backend sessions stay alive; open browser tabs briefly disconnect and reset their WebSocket `st.session_state` (unlike native client-side theme switching, which preserves session state).

#### Phase F.4 Theme Deployment Verification Notes
- **Streamlit versions:** Local interactive browser verification ran on Streamlit **`1.68.0`**; production EC2 runs Streamlit **`1.69.0`** (from the cached `frontend/requirements.txt` layer — unchanged during Phase F.4, no dependency upgrade or downgrade occurred).
- **Config validation:** All `49` theme and security configuration keys passed validation on both `1.68.0` and `1.69.0` with **zero configuration warnings**. Both `.streamlit/config.toml` and `frontend/.streamlit/config.toml` must remain byte-for-byte identical.
- **Preserved runtime state:** Frontend-only recreation (`docker compose up -d --no-deps --no-build frontend`) succeeded while the backend container ID, image ID, and `StartedAt` timestamp remained unchanged. Existing security flags (`showErrorDetails = false`, `toolbarMode = "minimal"`, `enableXsrfProtection = true`, `gatherUsageStats = false`), backend authentication/session isolation, Nginx checksums, and the `15 MiB` upload limit (`STREAMLIT_SERVER_MAX_UPLOAD_SIZE=15` / `MAX_UPLOAD_SIZE_BYTES=15728640`) remained unchanged.

```bash
cd /home/ubuntu/intelligent-questionnaire-rag

# 1. Tag current frontend image for rollback and save metadata outside repo
mkdir -p /home/ubuntu/<rollback-dir> && chmod 700 /home/ubuntu/<rollback-dir>
docker tag intelligent-questionnaire-rag-frontend:local intelligent-questionnaire-rag-frontend:<rollback-tag>
cp compose.yaml /home/ubuntu/<rollback-dir>/compose.yaml.bak

# 2. Pull verified fast-forward commit and validate Compose (no secrets printed)
git pull --ff-only
docker compose config --quiet

# 3. Rebuild and recreate ONLY frontend
docker compose build frontend
docker compose up -d --no-deps --no-build frontend
```

### Backend-Only Deployment (Invalidates Temporary Sessions)
Use when changes touch `app/`, `Dockerfile`, `requirements.txt`, or backend env vars. Recreating `backend` **invalidates all active temporary sessions** in `/app/session_store`.

```bash
cd /home/ubuntu/intelligent-questionnaire-rag

# 1. Tag current backend image for rollback
mkdir -p /home/ubuntu/rollback-pre-update && chmod 700 /home/ubuntu/rollback-pre-update
docker tag intelligent-questionnaire-rag-backend:local intelligent-questionnaire-rag-backend:rollback-pre-update
cp compose.yaml /home/ubuntu/rollback-pre-update/compose.yaml.bak

# 2. Pull, validate, rebuild, and recreate ONLY backend
git pull --ff-only
docker compose config --quiet
docker compose build backend
docker compose up -d --no-deps --no-build backend
```

### Post-Deployment Health Verification
```bash
cd /home/ubuntu/intelligent-questionnaire-rag
docker compose ps
docker compose exec -T backend python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=5).status)"
docker compose exec -T frontend python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5).read().decode().strip())"
docker compose exec -T frontend python -c "from streamlit import config; print('maxUploadSize=', config.get_option('server.maxUploadSize'))"
docker compose exec -T backend python -c "from app.core.config import settings; print('MAX_UPLOAD_SIZE_BYTES=', settings.MAX_UPLOAD_SIZE_BYTES)"
sha256sum -c /tmp/env.sha256.pre && rm -f /tmp/env.sha256.pre
```

External verification from **local Windows PowerShell**:
```powershell
curl.exe -s -o NUL -w "HTTPS / -> %{http_code}`n" https://intelligent-questionnaire.duckdns.org/
curl.exe -s -o NUL -w "HTTPS /api/v1/sessions/current -> %{http_code}`n" https://intelligent-questionnaire.duckdns.org/api/v1/sessions/current
curl.exe -s -o NUL -w "HTTPS /.env -> %{http_code}`n" https://intelligent-questionnaire.duckdns.org/.env
curl.exe -s -o NUL -w "HTTP / -> %{http_code} %{redirect_url}`n" http://intelligent-questionnaire.duckdns.org/
```
Expected: `200` on `/` (open-access public demo), `404` on `/api/v1/sessions/current` and `/.env`, and `301` redirect to `https://intelligent-questionnaire.duckdns.org/`.

---

## 8. Rollback Procedures

Always pass `--project-directory`, `--project-name`, and `--env-file` explicitly when referencing a backed-up `compose.yaml` stored outside the repository directory; otherwise Docker Compose resolves `.env` and relative bind mounts against the backup folder.

### Roll Back Frontend Only (Backend Untouched)
Substitute the backup tag and compose file path from the relevant deployment:

```bash
docker tag \
  intelligent-questionnaire-rag-frontend:<rollback-tag> \
  intelligent-questionnaire-rag-frontend:local

docker compose \
  --project-directory /home/ubuntu/intelligent-questionnaire-rag \
  --project-name intelligent-questionnaire-rag \
  --env-file /home/ubuntu/intelligent-questionnaire-rag/.env \
  -f /home/ubuntu/<rollback-dir>/compose.yaml.bak \
  up -d --no-deps --no-build frontend
```

### Roll Back Backend Only (Invalidates Active Sessions)
Substitute the backup tag and compose file path from the relevant deployment:

```bash
docker tag \
  intelligent-questionnaire-rag-backend:<rollback-tag> \
  intelligent-questionnaire-rag-backend:local

docker compose \
  --project-directory /home/ubuntu/intelligent-questionnaire-rag \
  --project-name intelligent-questionnaire-rag \
  --env-file /home/ubuntu/intelligent-questionnaire-rag/.env \
  -f /home/ubuntu/<rollback-dir>/compose.yaml.bak \
  up -d --no-deps --no-build backend
```

Verify `docker compose ps`, backend `/health/ready`, and frontend `/_stcore/health` after any rollback.
