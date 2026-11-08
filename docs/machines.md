# Rented machines

Nothing timed is reported from the laptop, and TensorFlow and Spark run on Linux only, so the
work runs on two rented machines: a CPU machine on AWS (data, baselines, the estimators, the
simulator, the index and engine benchmarks) and a GPU pod on RunPod (the two-tower, the
cross-encoder, the NRMS reference). Both are stopped by something on the machine itself, not by
a laptop that might lose its connection: 16 lost about US$15 to machines left running.

## The CPU machine (AWS, `deploy/aws/`)

One spot instance named `lede-cpu` in ca-central-1, 16 vCPU and 64 GB, Ubuntu 24.04, a 64 GB
gp3 disk. The launch takes the cheapest offer under the cap among m8i-flex, m7i, m8i and m6i
(all Intel, 4xlarge). Since 2026-11-08 it is an **m6i.4xlarge in ca-central-1d at US$0.28 an
hour**, and every timing in the README names the type it ran on; timings are compared only
within one type.

**Why not the first machine.** It took the cheaper offer, an m6a.4xlarge in ca-central-1b at
US$0.29, and was interrupted twice in its first hour, both times "no Spot capacity available
that matches your request". A persistent request waits for capacity in the same zone, so it was
terminated and the data fetched again. m8i-flex, which 15 found under 5 percent interruption
here, had no capacity in any of the three zones an hour later.

**Spend controls, in the order they bite.**

| Control | Where | What it does |
|---|---|---|
| Idle guard | `lede ops idle-guard`, as `lede-idle.service` | Powers off after thirty minutes with the whole machine at or under half of one core (3.1% on 16 vCPUs) |
| Lifetime cap | `lede-lifetime.service`, written by cloud-init before any project code arrives | Powers off 12 hours after every boot, whatever is running |
| Price cap | `MAX_PRICE_USD`, default US$0.36 | Above it AWS interrupts the instance rather than charging more |
| Budget | AWS Budgets, `lede-cpu` | Emails at 50, 80 and 100 percent of US$32 a month on this machine's spot and disk usage |

US$32 is the CA$60 hard stop (US$44 at 1.35) less US$12 kept for the RunPod GPU. Powering off
stops the instance (shutdown behaviour "stop"); stopped, it bills only its disk, about US$0.18 a
day. A spot interruption also stops it, and a run resumes from its last checkpoint.

**Access.** SSH with the key `~/.ssh/lede_cpu` from the desktop's current address only; IMDSv2
only; no instance role, so the machine holds no AWS credentials. The launching profile `lede` is
an IAM user that can run instances in ca-central-1 and stop, start or terminate only instances
tagged `project=lede` (`deploy/aws/iam-policy.json`); the account's own login is used once, to
create it.

**Secrets.** The Hugging Face token goes from a hidden prompt straight to `~/.lede.env` (mode
600) on the machine (`hf-token.sh`); it is never written on the desktop. The code goes as `git
archive HEAD`, so nothing ignored (no `.env`, no data, no private notes) reaches the machine.

**Steps.**

```bash
bash deploy/aws/iam-user.sh                     # once, with the account's own login
EMAIL=you@example.com bash deploy/aws/provision.sh   # launch, budget, setup, idle guard
bash deploy/aws/hf-token.sh                     # once per machine, typed by hand
bash deploy/aws/run.sh data fetch mind-small-train mind-small-dev
bash deploy/aws/pull.sh manifests/checksums.json     # then commit it
bash deploy/aws/provision.sh start              # after the guard has stopped it
bash deploy/aws/setup.sh                        # after a commit the machine needs
bash deploy/aws/teardown.sh                     # at the end; disk and all
```

## The GPU pod (RunPod)

Launched in week 2. `lede ops watchdog` deletes this project's pods (names starting `lede-`)
after thirty idle minutes or eight hours; with `--self` it runs on the pod and deletes the pod if
the watcher itself fails. RunPod is prepaid credit, so the balance loaded is its own hard cap.
