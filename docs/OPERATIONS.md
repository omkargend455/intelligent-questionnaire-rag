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

## 5. Managing Restricted Demo Credentials

Credentials for HTTP Basic Auth live outside the repository at `/etc/nginx/.htpasswd` (owner `root:www-data`, mode `640`, bcrypt hashed).

```bash
# Rotate password interactively (never pass password as a CLI argument)
sudo htpasswd -B /etc/nginx/.htpasswd questionnaire-demo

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

### Gemini API Errors
Symptoms: Answers or populated workbook rows report `provider_error:rate_limit`, `provider_error:auth_error`, `provider_error:timeout`, or `provider_error:api_error` (never silently treated as verified insufficient evidence).

- Check backend logs for sanitized provider error categories (no secrets or prompts are logged):
  ```bash
  docker compose logs --tail=100 backend | grep -iE 'gemini|llm|rate_limit|auth_error|timeout'
  ```
- Verify `GEMINI_API_KEY` is non-empty in `.env` without printing its value:
  ```bash
  grep -q '^GEMINI_API_KEY=.\+' /home/ubuntu/intelligent-questionnaire-rag/.env && echo "SET" || echo "EMPTY"
  ```
- Check Google AI Studio / Cloud Console quota limits and daily caps. Remember application-level retries are capped (`GEMINI_MAX_RETRIES=2`, `AGENT_MAX_LLM_CALLS_PER_QUESTION=6`, `MAX_LLM_CALLS_PER_WORKBOOK=60`).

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

## 9. Backup and Rollback

- **Pre-C.3 rollback artifacts:** `/home/ubuntu/rollback-pre-c3/` (`chmod 700`), tag `intelligent-questionnaire-rag-frontend:rollback-pre-c3`.
- **Shared `vector_store/` (unused in session mode):** Back up `index.faiss` and `metadata.json` together while `backend` is stopped before any shared-mode changes.
- **Explicit rollback command:** Always pass `--project-directory`, `--project-name`, and `--env-file` (see [DEPLOYMENT.md](DEPLOYMENT.md#8-rollback-procedures)).

---

## 10. AWS Cost Management & Pending Billing Protection

- **Current cost drivers:** `m7i-flex.large` EC2 runtime, 30 GB `gp3` EBS volume, public IPv4 address, outbound data transfer, and external Google Gemini API usage.
- **Pending item:** **AWS billing alerts / Budgets have been explicitly deferred by the project owner and remain incomplete.**
- **Recommended setup:**
  1. In **AWS Billing and Cost Management → Budgets**, create a monthly cost budget matching your expected threshold with email notifications at `50%`, `80%`, and `100%` (actual and forecasted), plus a credit-monitoring alert if using AWS credits.
  2. In **Google AI Studio / Cloud Console**, configure hard daily quota caps on the Gemini API key (billing alerts alone do not stop spending).
  3. Stop the EC2 instance when idle for extended periods (note DuckDNS IP update requirement on restart).

---

## 11. Emergency Public-Access Shutdown

To immediately remove public access while preserving SSH administration and host data:

```bash
# 1. Close public HTTPS immediately at host firewall (preserves SSH)
sudo ufw deny 443/tcp
sudo ufw status

# 2. Optional: also stop Nginx
sudo systemctl stop nginx

# 3. Optional: stop application containers (backend stop invalidates temporary sessions)
cd /home/ubuntu/intelligent-questionnaire-rag && docker compose stop
```

In the AWS Console, you can additionally remove the inbound TCP `80` and `443` rules from the EC2 security group while keeping TCP `22` restricted to `<admin-ipv4>/32`.
