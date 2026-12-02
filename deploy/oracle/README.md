# Deploying on Oracle Cloud Always Free

Run the full production stack (Caddy HTTPS, app workers, PostgreSQL, Valkey) on Oracle Cloud's free Ampere
(ARM64) virtual machine. The stack was tested on ARM64 with the same images.

> Oracle's free-tier limits and rules change; check the current "Always Free" terms. Oracle may reclaim Always Free
> VMs that stay idle for a long time. This deployment is a demo of a research-licensed model: treat it as such, and
> read the [production checklist](../README.md#production-checklist) before inviting real users.

## 1. Create the VM (Oracle Cloud console)

1. Sign up at cloud.oracle.com and choose a home region that has Ampere capacity.
2. **Compute → Instances → Create instance**:
   - Image: **Canonical Ubuntu 24.04** (or 22.04).
   - Shape: **VM.Standard.A1.Flex** (Ampere). 2 OCPUs and 12 GB RAM is plenty; up to the free allowance.
   - Networking: create a VCN with a public subnet, and assign a public IPv4 address.
   - SSH keys: upload your public key, or download the generated private key.
3. **Open ports 80 and 443**: Networking → Virtual cloud networks → your VCN → Security Lists → Default Security
   List → **Add Ingress Rules**: source `0.0.0.0/0`, TCP, destination port `80`; repeat for `443`.
   (The setup script opens the VM's own firewall; this step opens Oracle's network firewall.)

## 2. Point a domain at the VM

The browser only allows the camera over HTTPS, and HTTPS needs a domain name. Create an `A` record pointing to the
VM's public IP: any domain you own, or a free name from a dynamic-DNS service such as DuckDNS.

## 3. Copy the model files (from your computer)

Model files never go through Git. From the repository root on your computer:

```bash
bash deploy/oracle/upload-models.sh ubuntu@<vm-public-ip> -i ~/.ssh/<your-oracle-key>
```

It uploads `models/eyeband_ir50_v0.1.onnx.enc`, the two liveness models and the face detector
(`~/.insightface/models/buffalo_l/det_10g.onnx`) to `/srv/eyeauth/models` on the VM. The model key is not uploaded.

## 4. Run the setup script (on the VM)

```bash
ssh -i ~/.ssh/<your-oracle-key> ubuntu@<vm-public-ip>
curl -fsSLO https://raw.githubusercontent.com/utkarshverma439/EyeAuth/production/deploy/oracle/setup.sh
sudo bash setup.sh --domain auth.example.com
```

It asks once for the model key (paste it; it is not shown and is stored only in `/opt/eyeauth/deploy/.env`,
mode 600). Then it:

1. installs system updates, automatic security updates, a swap file and Docker;
2. opens ports 80/443 in the VM firewall (Oracle's Ubuntu images block them by default);
3. clones the `production` branch to `/opt/eyeauth`;
4. checks the model files and makes them readable by the app container only;
5. writes `deploy/.env` with fresh random secrets (store key, database and cache passwords) and the model hash from
   `models/manifest.json`;
6. sizes the stack from the VM's CPUs and memory, builds the image and starts everything;
7. installs a nightly database backup to `/srv/eyeauth/backups` (kept 14 days);
8. waits until `https://<domain>/readyz` answers.

Options: `--level standard|high|maximum`, `--replicas N`, `--workers N`, `--branch NAME`, `--no-swap`.

**Back up the store key** right away (`sudo grep STORE_KEY /opt/eyeauth/deploy/.env`) in a password manager.
Without it, nobody can sign in with Face ID again after a reinstall.

## 5. Day-to-day

| Task | Command (on the VM) |
|---|---|
| Update to the latest `production` | `sudo bash /opt/eyeauth/deploy/oracle/setup.sh --domain auth.example.com --update` |
| Status | `sudo docker compose -f /opt/eyeauth/deploy/docker-compose.yml --env-file /opt/eyeauth/deploy/.env ps` |
| Logs | `sudo docker compose -f /opt/eyeauth/deploy/docker-compose.yml --env-file /opt/eyeauth/deploy/.env logs -f --tail 100` |
| Restart | `sudo docker compose -f /opt/eyeauth/deploy/docker-compose.yml --env-file /opt/eyeauth/deploy/.env restart app` |
| Backups | `ls /srv/eyeauth/backups` |

The stack restarts by itself after a reboot.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `https://<domain>` times out | ports 80/443 not open in the VCN security list (step 1.3), or DNS not pointing at the VM yet |
| certificate errors | DNS was wrong when Caddy started; fix DNS, then `restart caddy` |
| app keeps restarting | wrong model key or missing model file: check `logs app` |
| `/readyz` returns 503 | the check that is `false` names the problem (models, database or redis) |
