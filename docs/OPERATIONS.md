# Operations Runbook

Routine maintenance, monitoring, troubleshooting, and emergency procedures for the EC2 production deployment of **Intelligent Questionnaire RAG**.

- Commands are for the **remote Ubuntu EC2 host** unless marked **Local Windows PowerShell**.
- Never commit, paste, or log `.env` values, `API_KEY`, `GEMINI_API_KEY`, Basic Auth passwords, SSH private keys, session tokens, or DuckDNS tokens.

---

## 1. Starting and Stopping EC2 Safely

### Before Stopping EC2
1. Confirm no active demos/users are relying on temporary sessions (stopping destroys in-memory sessions).
2. Stop Docker services gracefully so files flush cleanly:
   ```bash
   cd /home/ubuntu/intelligent-questionnaire-rag
   docker compose stop
   ```
3. Stop the instance from the AWS EC2 Console.

### After Starting EC2
1. Check the instance's new **public IPv4 address** in the AWS Console (no Elastic IP is configured).
2. Update the **DuckDNS `A` record** for `intelligent-questionnaire.duckdns.org` if the public IPv4 changed.
3. Update the AWS security group SSH (`22/tcp`) rule if your administrator IPv4 changed.
4. Connect via SSH and verify Nginx and Docker services started automatically (`restart: unless-stopped`):
   ```bash
   cd /home/ubuntu/intelligent-questionnaire-rag
   systemctl is-active nginx
   docker compose ps
   ```
5. Verify HTTPS access from local Windows PowerShell (`401` on `/`, `301` on HTTP `/`).

---

## 2. Managing Docker Services

```bash
cd /home/ubuntu/intelligent-questionnaire-rag

# Start (respects backend health dependency)
docker compose up -d --wait

# Graceful stop (preserves named volume & host bind mounts)
docker compose stop

# Restart single service
docker compose restart frontend
docker compose restart backend   # Invalidates all active temporary sessions

# Avoid destructive commands in production:
# NEVER run `docker compose down -v` or `docker system prune` blindly.
```

---

## 3. Health & Resource Monitoring

### Container Health & Restart Counts
```bash
cd /home/ubuntu/intelligent-questionnaire-rag
docker compose ps
for svc in backend frontend; do
  cid=$(docker compose ps -q "$svc")
  docker inspect --format "$svc HEALTH={{.State.Health.Status}} RESTARTS={{.RestartCount}} OOM={{.State.OOMKilled}} STARTED={{.State.StartedAt}}" "$cid"
done
```

### CPU, RAM, Disk, Swap & PIDs
```bash
docker stats --no-stream --format 'NAME={{.Name}} CPU={{.CPUPerc}} MEM={{.MemUsage}} PIDS={{.PIDs}}'
free -h
df -h / /home/ubuntu/intelligent-questionnaire-rag
```

### Port Binding Check
```bash
ss -tlnp | grep -E ':(80|443|8000|8501)\b'
```
Confirm `8000` and `8501` bind exclusively to `127.0.0.1`.

---

## 4. Reviewing Privacy-Safe Logs

Application logs intentionally exclude filenames, worksheet names, query strings, question text, answers, document content, API keys, and session tokens.

```bash
cd /home/ubuntu/intelligent-questionnaire-rag

# Recent backend operational logs (app.requests, app.lifecycle, app.services.session_manager)
docker compose logs --tail=100 backend

# Recent frontend startup/runtime logs
docker compose logs --tail=50 frontend

# Nginx privacy-safe access log & critical error log
sudo tail -n 50 /var/log/nginx/access.log
sudo tail -n 50 /var/log/nginx/error.log
```

Docker rotates container JSON logs at `10m` × `3` files per container. Nginx logs rotate via system `logrotate`.

---

## 5. Managing Optional Basic Auth Credentials (Loopback / Rollback)

Public HTTPS currently runs with `auth_basic off;`. Credentials for the private loopback listener (`127.0.0.1:80`) and optional restricted-access rollback live outside the repository at `/etc/nginx/.htpasswd` (owner `root:www-data`, mode `640`, bcrypt hashed).

```bash
# Rotate password interactively (never pass password as a CLI argument)
sudo htpasswd -B /etc/nginx/.htpasswd <demo-username>

# Verify permissions without reading file contents
stat -c '%a %U:%G %s %n' /etc/nginx/.htpasswd

# Reload Nginx only if config changed (password updates take effect immediately)
sudo nginx -t && sudo systemctl reload nginx
```

---

## 6. Certificate Expiry & Renewal

```bash
# Check active certificate validity dates
sudo certbot certificates

# Confirm renewal timer is active
systemctl status certbot.timer --no-pager

# Test renewal without waiting for random jitter or forcing issuance
sudo certbot renew --dry-run --no-random-sleep-on-renew

# Confirm deploy hook exists and is executable
ls -la /etc/letsencrypt/renewal-hooks/deploy/10-nginx-reload.sh
```

> **Note:** `certbot renew --dry-run` has been verified, but an actual scheduled production renewal has not yet occurred. Check expiry periodically.

---

## 7. Troubleshooting

### SSH Connectivity Timeout
1. Check your current public IPv4 (e.g., from your workstation).
2. Because ISP IPs are dynamic, update the AWS security group inbound rule for TCP `22` to `<new-admin-ipv4>/32`.
3. Verify the EC2 instance is running and DuckDNS/IP matches the instance's current public IPv4.
4. Connect with verbose output (**Local Windows PowerShell**):
   ```powershell
   ssh -v -i "$HOME\Downloads\questionnaire-rag-key.pem" ubuntu@<ec2-public-ip>
   ```

### Gemini Free-Tier Quotas & Provider Errors
Observed free-tier provider limits for `gemini-3.5-flash-lite` during deployment (provider-controlled and subject to change):
- **15 RPM**, **250,000 TPM**, **500 RPD**.
- Application endpoint rate limits do **not** guarantee provider-level quota compliance: a single workbook population can issue up to **60** logical LLM calls (`6` per question), and application retries (`GEMINI_MAX_RETRIES=2` on `429`/`503`) can increase actual provider request counts.

Symptoms: Answers or populated workbook rows report `provider_error:rate_limit`, `provider_error:auth_error`, `provider_error:timeout`, or `provider_error:api_error` (never silently treated as verified insufficient evidence).

- Check backend logs for sanitized provider error categories (no secrets or prompts are logged):
  ```bash
  docker compose logs --tail=100 backend | grep -iE 'gemini|llm|rate_limit|auth_error|timeout'
  ```
- Verify `GEMINI_API_KEY` is non-empty in `.env` without printing its value:
  ```bash
  grep -q '^GEMINI_API_KEY=.\+' /home/ubuntu/intelligent-questionnaire-rag/.env && echo "SET" || echo "EMPTY"
  ```
- Check Google AI Studio / Cloud Console quota limits and daily caps.

### Open-Access Operational Limitations
- **Workspace-slot exhaustion:** `MAX_ACTIVE_SESSIONS=10` with `3600s` idle timeout allows one anonymous client or script to occupy all slots temporarily.
- **Shared process-local rate limits & concurrency:** Single-worker (`--workers 1`) buckets and concurrency permits (`2`) are shared across all users; distributed IPs bypass Nginx per-IP limits.
- **Shared Gemini quota exhaustion:** Concurrent full workbooks can quickly saturate free-tier RPM/RPD caps.
- **Advisory privacy notices:** UI warnings cannot technically prevent users from submitting sensitive documents.

### HTTP 429 (Rate Limited)
Determine whether Nginx or FastAPI returned `429`:
- **Nginx static assets (`429` on `/static/`):** Verify `/etc/nginx/sites-available/questionnaire-rag-https` still has `location /static/` using `streamlit_static_req` (`100r/s`, `burst=200 nodelay`) and `streamlit_static_conn` (`64`).
- **Nginx app routes (`429` on `/` or WebSocket):** Normal burst limit is `10r/s`, `burst=30`, `conn 20` per IP. Wait a few seconds and retry.
- **FastAPI protected endpoints:** Check `Retry-After` header. Global per-endpoint buckets are `2/min` (`documents/upload`, `questionnaires/populate`), `5/min` (`answers/generate`), and `10/min` (`sessions`, `questionnaires/upload`). Wait for the sliding window to reset.
- **`POST /api/v1/sessions` capacity `429`:** Active session cap (`MAX_ACTIVE_SESSIONS=10`) reached. Wait for idle expiry or ask active users to click **Clear workspace**.

### HTTP 503 (Busy / Unavailable)
- **Global concurrency guard:** `MAX_CONCURRENT_EXPENSIVE_OPS=2` is saturated; returns `503` with `Retry-After: 5`. Retry once current work finishes.
- **Backend unhealthy:** Check `docker compose logs --tail=50 backend` and `curl -i http://127.0.0.1:8000/health/ready`.

### HTTP 409 (Session Conflict)
- `MAX_CONCURRENT_OPS_PER_SESSION=1` prevents concurrent upload/preview/answer/populate/delete within the same workspace. Wait for the active request to finish, then retry. Credentials are preserved.

### HTTP 507 (Storage Exhausted)
- Either `MAX_TOTAL_SESSION_STORAGE_BYTES=1 GiB` or `MIN_FREE_DISK_BYTES=512 MiB` was reached. Inspect host disk (`df -h /`) and active session directory count (`docker compose exec -T backend python -c "from pathlib import Path; print(len(list(Path('/app/session_store').glob('sess_*'))))"`).

---

## 8. Temporary Workspace Cleanup

- **Normal cleanup:** Users click **Confirm delete workspace** → **Clear workspace** in the sidebar.
- **Abandoned tabs:** Sessions remain active until idle expiry (`3600s`) or max lifetime (`14400s`), swept every `300s` by the backend cleanup task.
- **Count active session dirs safely (no tokens or content):**
  ```bash
  docker compose exec -T backend python -c "from pathlib import Path; p=Path('/app/session_store'); print('active_dirs=', len([d for d in p.iterdir() if d.is_dir() and d.name.startswith('sess_')]))"
  ```
- **Emergency wipe of all temporary sessions:** Recreating the backend (`docker compose up -d --no-deps --force-recreate backend`) invalidates all in-memory sessions and triggers startup orphan cleanup.

---

## 9. Native Appearance Modes & Known UI Limitations

The Streamlit frontend provides native **System**, **Light**, and **Dark** appearance modes via the top-right three-dot menu (`⋮`), alongside the **About** entry (preserving `toolbarMode = "minimal"`). No custom CSS, JavaScript, theme-synchronization callbacks, or forced reruns were introduced.

- **Default & persistence:** `System` is selected by default and follows the device `prefers-color-scheme` preference. Preferences are stored in browser `localStorage` under a pathname-scoped key (`stActiveTheme-<pathname>-v2`). Same-route reload persistence passed verification; direct navigation or reload on a different route may revert the selected radio option to `System`.
- **Workspace preservation:** Native theme switching happens purely client-side and preserves active workspace state, uploaded document metadata, questionnaire previews, generated answers, and download controls without making backend requests. By contrast, a full browser refresh retains the existing temporary-workspace reset behavior (new WebSocket session).
- **Evaluation Dashboard & Plotly caveat:** The **Evaluation Dashboard** remains hidden and guarded when `SESSION_MODE_ENABLED=true`. In shared local mode, Plotly chart backgrounds and axis text update immediately on live theme switches, whereas categorical bar and legend colors may keep the palette resolved at initial render until the next rerun.
- **Accessibility & layout notes:** Core text, surface, button, and chart contrast ratios were checked, but full WCAG conformance has **not** been established. Minor existing layout truncation remains documented at `1280×800` (e.g., long download button labels, uploaded filename chips, narrow table column headers, Dashboard `"Evaluation"` button label, and sidebar scrolling when a workspace is active).

---

## 10. Backup and Rollback

- **Backup path convention:** Timestamped root-owned Nginx backups live under `/root/nginx-backup-<timestamp>/` (`chmod 700`, files `600`); frontend image rollback metadata lives under `/home/ubuntu/rollback-<label>/`.
- **Shared `vector_store/` (unused in session mode):** Back up `index.faiss` and `metadata.json` together while `backend` is stopped before any shared-mode changes.
- **Explicit Compose rollback command:** Always pass `--project-directory`, `--project-name`, and `--env-file` (see [DEPLOYMENT.md](DEPLOYMENT.md#8-rollback-procedures)).

### Emergency Basic Auth Restoration (Public HTTPS)
```bash
sudo install -o root -g root -m 644 \
  /root/nginx-backup-<timestamp>/questionnaire-rag-https \
  /etc/nginx/sites-available/questionnaire-rag-https

sudo nginx -t && sudo systemctl reload nginx
# Note: proxy_read_timeout (600s) is an inactivity timeout, not an absolute
# WebSocket connection lifetime. Existing active WebSockets can survive a graceful
# reload beyond 600s. To drop them immediately, restart Nginx instead:
# sudo nginx -t && sudo systemctl restart nginx
```
Verify externally that anonymous `HTTPS /` returns `401`:
```powershell
curl.exe -s -o NUL -w "%{http_code}`n" https://intelligent-questionnaire.duckdns.org/
```

---

## 11. AWS Cost Management

- **Configured budget:** Recurring monthly **gross** cost budget of **$25** (excluding credits), with actual-spend alerts at **50%**, **80%**, and **100%**, and a forecasted-spend alert at **100%**.
- **Important:** AWS budget alerts are **notification-only**, not hard spending caps. Monitor credit usage and billing regularly.
- **Cost drivers:** `m7i-flex.large` EC2 runtime, 30 GB `gp3` EBS volume, public IPv4 address, outbound data transfer, and external Google Gemini API usage (currently free tier).
- Stop the EC2 instance when idle for extended periods (remember to update the DuckDNS `A` record if the public IPv4 changes after stop/start).

---

## 12. Emergency Public-Access Shutdown

Because UFW evaluates rules **top-down (first match wins)**, appending `sudo ufw deny 443/tcp` sits below an existing `ALLOW 443/tcp` rule and has no effect. Remove the existing allow rule(s) instead while preserving SSH (`22/tcp`):

```bash
# 1. Inspect numbered rules and delete existing IPv4 + IPv6 HTTPS allow rules
sudo ufw status numbered
sudo ufw delete allow 443/tcp
sudo ufw status verbose   # Confirm no ALLOW 443/tcp remains (delete IPv6 rule by number if present)

# Alternative 1: Stop Nginx immediately (also terminates all active WebSockets)
# sudo systemctl stop nginx

# Alternative 2: Stop application containers (backend stop invalidates temporary sessions)
# cd /home/ubuntu/intelligent-questionnaire-rag && docker compose stop
```

Verify externally from **Local Windows PowerShell** that TCP `443` is unreachable (`False`):
```powershell
$c = New-Object System.Net.Sockets.TcpClient
$iar = $c.BeginConnect("<ec2-public-ip>", 443, $null, $null)
$ok = $iar.AsyncWaitHandle.WaitOne(3000, $false) -and $c.Connected
$c.Close()
Write-Output "EXTERNAL_TCP_443_REACHABLE=$ok"
```

In the AWS Console, you can also remove inbound TCP `80` and `443` rules from the EC2 security group while keeping TCP `22` restricted to `<admin-ipv4>/32`.
