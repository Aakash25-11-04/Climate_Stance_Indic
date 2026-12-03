# Deploying the web app on Azure (Azure for Students)

Result: the drag-and-drop web app running all the time at `http://<VM public IP>:7860`, with the full v2 model
(11 models), on an Azure virtual machine paid for by the free student credit.

## What you need

- An **Azure for Students** subscription: https://azure.microsoft.com/free/students (sign up with your Bennett
  University email; it gives free credit and normally needs no credit card).
- About 30–40 minutes for the first setup (most of it is waiting for downloads).

## Step 1. Create the virtual machine (Azure Portal)

Portal → **Virtual machines** → **Create** → **Azure virtual machine**.

| Setting | Value |
|---|---|
| Subscription | Azure for Students |
| Resource group | Create new: `stance-rg` |
| Virtual machine name | `stance-vm` |
| Region | any region where the size below is available (e.g. Central India) |
| Image | **Ubuntu Server 24.04 LTS – x64 Gen2** |
| Size | **Standard_E2s_v5** (2 vCPU, 16 GB RAM). Alternatives with ≥ 16 GB: Standard_B4ms, Standard_D4s_v5 |
| Authentication type | SSH public key; Username `azureuser`; Key pair name `stance-vm_key` |
| Inbound port rules | Allow selected ports: **SSH (22)** |

**Disks** tab: OS disk size **64 GiB**, Standard SSD.

**Review + create** → **Create** → **Download private key and create resource**. Keep the downloaded
`stance-vm_key.pem` file safe (you need it to log in).

When it finishes, open the VM and copy its **Public IP address**.

> If a size is greyed out or the creation fails with a quota error, try another size from the list or another
> region. Student subscriptions only allow some sizes per region.

## Step 2. Log in to the VM from your laptop

In PowerShell (Windows has `ssh` built in):

```powershell
cd $HOME\Downloads
ssh -i .\stance-vm_key.pem azureuser@<PUBLIC_IP>
```

Type `yes` the first time. If ssh complains that the key file permissions are too open, run once:
`icacls .\stance-vm_key.pem /inheritance:r /grant:r "$($env:USERNAME):(R)"`.

## Step 3. Open port 7860

Portal → your VM → **Networking** → **Network settings** → **Create port rule** → **Inbound port rule**:

| Field | Value |
|---|---|
| Destination port ranges | `7860` |
| Protocol | TCP |
| Action | Allow |
| Name | `stance-app` |

## Step 4. Install and start the app (one command, on the VM)

In the ssh window from step 2:

```bash
curl -fsSL https://raw.githubusercontent.com/Aakash25-11-04/Climate_Stance_Indic/main/deploy/azure/setup.sh | bash
```

It installs everything, downloads the model (about 10 GB), and starts the app as a service that also starts
automatically when the VM boots. Watch it load:

```bash
sudo journalctl -u stance-app -f
```

When you see `Running on local URL: http://0.0.0.0:7860`, press Ctrl+C (the app keeps running) and open
**http://<PUBLIC_IP>:7860** in any browser.

## Everyday use

| Task | Command (on the VM) |
|---|---|
| Is it running? | `sudo systemctl status stance-app` |
| See the log | `sudo journalctl -u stance-app -n 50` |
| Restart | `sudo systemctl restart stance-app` |
| Update to the latest code on GitHub | run the step 4 command again |

## Saving the free credit

The VM costs credit for every hour it is **running**, roughly a few dollars a day for a 16 GB size (the portal
shows the exact price when you pick the size). To save credit:

- **Stop** the VM in the portal when you do not need the website (the disk is kept, and the app starts again by
  itself when you **Start** the VM). Stopped VMs cost only a little for the disk.
- Or set **Auto-shutdown** (VM → Operations → Auto-shutdown) for a time each night.
- After a stop/start the public IP can change; to keep one address, set the IP to **Static** (VM → Networking →
  public IP → Configuration). A static IP has a small cost.
- When the evaluation is over, delete the resource group `stance-rg` to remove everything.
