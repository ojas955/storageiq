# StorageIQ

**AI-powered intelligent storage optimizer for Linux.**

Analyses file usage, finds duplicate and unused files, forecasts future storage
needs, and produces cleanup and archiving recommendations — with the safety
model and kernel integration a Linux system actually deserves.

| Layer | Technology |
| --- | --- |
| Core | Python 3.9+ · stdlib `sqlite3` · no ORM |
| ML | scikit-learn — HistGradientBoosting, IsolationForest, KMeans; NumPy |
| Language | Local LLM via Ollama (any small instruct model), schema-constrained |
| Kernel | `/proc/mounts` · `statvfs` · `/sys/block` · `FICLONE` · `inotify` · systemd |
| API | FastAPI · Uvicorn |
| Dashboard | Hand-written HTML/CSS/SVG — no bundler, no npm, no CDN |
| CLI | argparse · rich |

```bash
./install.sh
.venv/bin/storageiq doctor      # what this machine supports, and what it costs
.venv/bin/storageiq scan ~      # analyse
.venv/bin/storageiq serve       # dashboard on http://127.0.0.1:8765
```

**Runs entirely offline.** No API keys, no accounts, no hosted services, no
telemetry. The language model runs on your own machine, and only paths, sizes
and timestamps ever reach it — never file contents. For a tool whose input is a
list of every file you own, that is not a feature, it is the baseline.

---

## Why this is a *Linux* tool, not a file walker that runs on Linux

The problem statement asks for AI capabilities integrated into the **OS
ecosystem**. Four things here are impossible to do portably, and each changes
an answer the tool gives.

### 1. `atime` on Linux is not what it looks like

Almost every Linux mount runs `relatime`: the kernel only refreshes
`st_atime` when the stored value is already more than 24 hours old, or older
than `mtime`. Flash-conscious setups run `noatime`, where it never moves at
all — and the field still contains a plausible-looking timestamp, which is
precisely why a naive reader trusts it.

Every "unused files" tool leans on this timestamp. StorageIQ reads the mount's
actual policy from `/proc/mounts`, converts it into a confidence weight, and
blends `atime` with `mtime` by that weight instead of picking one:

| Mount option | Confidence | What staleness scoring does |
| --- | --- | --- |
| `strictatime` | 1.00 | trusts `atime` |
| `relatime` (default) | 0.75 | blends, floored at `mtime` |
| `noatime` | 0.00 | falls back to `mtime` and **says so in the UI** |

Under `noatime` the machine-learning model **refuses to train at all**, because
its labels would come from a field the kernel stopped maintaining — it would
learn the mount option. The real fix is the inotify agent below.

### 2. Reflink deduplication — reclaim the bytes, keep every file

On btrfs, XFS (`reflink=1`) and bcachefs, two files can share physical extents
while remaining independent inodes. That makes a strictly better answer
available for exact duplicates than deleting them:

|  | bytes returned | paths that still work |
| --- | --- | --- |
| delete four of five copies | yes | 1 of 5 |
| **reflink four of five copies** | **yes** | **5 of 5** |

Nothing that referenced those paths breaks, and nothing needs restoring later.
Support is **probed, not assumed** — checking the filesystem name is wrong on
XFS, where reflink is a mkfs-time feature that only became default in xfsprogs
5.1, so an ordinary older XFS volume reports `xfs` and rejects the ioctl.

### 3. The reclaimable space a file walk cannot see

On a real desktop the biggest wins are usually not duplicate photos. They are
the operating system's own bookkeeping:

```
/var/cache/apt/archives     every .deb downloaded since install
/var/log/journal            systemd's binary logs — default cap is 10% of the disk
/var/lib/docker/overlay2    dangling layers from images built months ago
/var/lib/snapd/snaps        three revisions of every snap, each a full squashfs
/boot + /lib/modules        superseded kernels and their module trees
~/.cache/pip, ~/.npm        package caches with no upper bound at all
```

A generic scanner sees ordinary files and offers to delete some — which is
wrong twice over. Removing `.deb` files by hand leaves APT's index inconsistent;
hand-editing docker's overlay store corrupts every image on the machine. Each
subsystem has a *correct* reclamation command, and knowing that is the
difference between a file browser and a tool that understands the machine.

**So system-level findings are reported and explained, never executed.** They
need root and they are another tool's state. User caches under `$HOME` are the
user's own files, reversible through the trash — those are offered as actions.

### 4. Files are trashed to the freedesktop.org spec, not a private folder

A file StorageIQ removes appears in your own GNOME/KDE trash, with the desktop's
own Restore button working on it. `$topdir/.Trash-$uid` is used for other
volumes so a "delete" never silently copies gigabytes across a USB bus.

Plus: `statvfs` `f_bavail` vs `f_bfree` (ext4's 5% root reservation is why "df
says 3 GB free" and writes still fail), `/sys/block/<dev>/queue/rotational` to
clamp hashing threads on spinning disks, and `/proc/*/fd` to refuse to touch a
file a live process is holding open.

---

## How each requirement is met

### Analyses file usage

`core/scanner.py` walks with `os.scandir`, reading **metadata only** — not one
byte of file content. It records `st_size` *and* `st_blocks * 512`, because on
Linux those routinely disagree in ways that matter: sparse `qcow2` images, btrfs
transparent compression, extents already shared by a previous reflink. Every
"you will get back N bytes" figure uses the allocated number.

`ai/staleness.py` scores each file 0–100 against a **per-category horizon**,
because one global threshold is the standard mistake — at 90 days it flags every
family photo, at 900 it never flags the installer you downloaded once in March:

| Category | Days to full staleness |
| --- | --- |
| temp | 14 |
| build · log · cache | 30 |
| package (installers) | 60 |
| archive · disk image | 180 |
| document · video | 365 |
| code · model | 545 |
| audio | 730 |
| **image (photos)** | **900** |

The curve is exponential rather than linear: most of the signal arrives early,
and there is no useful difference between four years unused and five.

### Identifies duplicate and unused files

A cheap-to-expensive cascade that spends I/O only where it can pay off:

0. **Collapse hard links.** Files sharing `(st_dev, st_ino)` are one file with
   several names. Reporting them as duplicates promises a saving of *zero
   bytes* and, if acted on, removes a path something depends on while freeing
   nothing. This is the most damaging bug the module can have.
1. **Group by exact size** — free, from metadata already collected.
2. **Quick digest** of head + tail + size — 128 KB per candidate.
3. **Full BLAKE2b digest** — only for stage-2 survivors.

The surviving copy is **elected, not stumbled upon**: a deliberate location
beats `~/Downloads`, older beats newer, shallower beats deeper, path as final
tie-break — so two runs over an unchanged disk always name the same file.

**Near-duplicates too**, which exact hashing is structurally blind to: photo
bursts and re-encodes (dHash over a 9×8 greyscale downscale) and document
revisions (SimHash over word 4-grams). One changed EXIF field or one added
sentence and the digests share nothing. These are **never auto-removed** —
different bytes are different files, and a near-duplicate can be the only
full-resolution copy.

### Predicts future storage needs

Two history sources. Measured `statvfs` snapshots from the systemd timer win
once four distinct days exist. Before that — the run where a user decides
whether the tool is worth keeping — the curve is **reconstructed from a single
scan**: a file created on 2025-03-04 has occupied its bytes since that day, so
sorting by origin timestamp and running a cumulative total recovers real growth
from one walk. It is then **anchored** so its final point equals measured disk
usage, because reconstruction gets the shape right and the level wrong.

**Model selection is a holdout backtest, not R².** Comparing fit statistics on
the data the models were fitted to always rewards the more flexible model — a
quadratic cannot explain *less* variance than a line. Each candidate (linear,
damped, quadratic) is fitted on the earlier part of the series and scored on the
part it never saw; the winner is then refit on everything, and a curve must beat
the line by 5% to be preferred at all.

Output is a projection with a 95% band widening as √time, and **days until 90%
capacity** — 90%, not 100%, because ext4's last 5% is root-reserved and a
desktop session starts failing long before a volume reports full.

### Provides intelligent cleanup and archiving recommendations

A deterministic rule engine owns **every number**: duplicate waste, cold-category
totals, OS cache sizes, capacity pressure. It runs with nothing else installed.

Regenerable categories (build output, caches, logs) are offered for removal;
user data is offered for **archiving** into a verified `tar.zst`. And the
recommendation is tied to the deadline — *"reclaiming 12.4 GB moves your 90%
date from 5 November to 15 January"* — because "reclaim 12 GB" is not a decision
a user can act on and "this buys you 71 days" is.

---

## The machine learning, and what it refuses to do

### Cold-file prediction — learned from *this* machine's history

The category-horizon rule encodes one opinion about how long a video stays
interesting, identical on every machine. A media server and a build box do not
agree, and the evidence for what this user's files actually do is already in the
scan.

**Labels come from an elapsed window, so no future data is needed.** Every file
that existed at `T0 = now − 90 days` either was or was not touched in the 90
days since. That outcome is the label.

**The obvious version of this leaks, and the guard against it is the design.**
"Days since modification" for a file modified *inside* the window is negative at
T0, and clamping it to zero hands the model a perfect predictor of a label it
was already given. Training is therefore restricted to files with
`mtime <= T0`, which turns it into a real question: *given a file nobody has
written since T0, did anyone read it in the 90 days that followed?*

Three refusals, all of which fall back to the heuristic and say why:

- `noatime` mount → the labels would encode the mount option.
- Fewer than 300 usable examples, or a minority class under 5%.
- **Held-out AUC below 0.60** — no better than the rule it would replace.

Above that bar, scores are **blended toward the heuristic in proportion to
demonstrated skill**, so a model that scrapes past 0.60 cannot overrule a rule a
human has sanity-checked. Feature importance is permutation-based, not impurity
gain, which is biased toward high-cardinality columns.

### Growth attribution and anomaly detection

Every disk tool draws the current state. None answer what a user with a full
disk is actually asking: *my drive gained 40 GB this year — what did that, and
when?* Growth is bucketed per month per top-level folder, and unusual months are
flagged by an IsolationForest over log-scaled growth, **confirmed by a modified
z-score** (median and MAD, because a single 30 GB month drags a mean far enough
to hide itself). The output is a sentence, not a shape:

```
2026-02: 11.0 GB arrived, mostly in Downloads (disk_image)
```

### The local language model, and why it was demoted

The model's role was originally to rephrase each finding for the user. Running
it against real findings with `llama3.2:3b` produced three failures that the
numeric quality gate could not catch — because it checks figures, and every
figure in them was correct:

| Source text | What the model wrote |
| --- | --- |
| "Large on Android projects; regenerated on build." | "you have a large file **called Large** on your Android projects" |
| "Re-downloaded on the next build - can be slow." | "**This disk** was re-downloaded during the next build" |
| duplicate finding, 3 of 4 copies redundant | "we recommend **deleting one copy**" |

The first two share a cause: a sentence fragment gives a small model too little
context and it manufactures the rest. The third is worse — handing it the
*action* invited it to reason about which copies to remove, which it cannot do
and does not need to, because the plan already knows.

So: findings carrying a command are never rewritten, bodies under 120 characters
are never rewritten, the action is withheld, and the system prompt forbids saying
what to do. With those in place the remaining rewrites are accurate — **but the
layer is opt-in (`--llm-rewrite`) rather than on by default**, because a numeric
gate cannot certify meaning and this tool's output gets acted on.

The model stays fully enabled where it is genuinely safe: **natural-language
queries**, where its output is validated field by field against a whitelist and
cannot corrupt a finding.

### Ask your disk a question

```
$ storageiq ask "videos bigger than 500MB I haven't watched in a year"
understood as: video files; over 500.0 MB; untouched for 365+ days (rules)
```

Storage questions have a small, regular vocabulary, so a regex parser covers
them, costs nothing, and works with no model installed — and when the query says
"500 MB" the parser has *seen* that string rather than inferred it. The local
model only fills fields the parser missed, and a model-proposed path fragment
must actually appear in the question, or "photos" silently becomes a
`Pictures/` filter and every result vanishes with no explanation.

**The model never emits SQL and never sees the schema.** The filter compiles to
a parameterised query over a column whitelist. The interpretation is always
shown above the results, because a natural-language interface that silently
guesses wrong is worse than none at all — and the next button in this one
deletes things.

---

## Safety: three independent layers

**1. Nothing destructive happens without `--commit`.** The convention is
inverted from the usual `--dry-run` on purpose: the safe mode is the one you get
by forgetting.

**2. A deny-list that can only say no.** It runs after all the scoring, and
refuses OS trees and package-manager databases, kernel pseudo-filesystems,
credential stores (`~/.ssh`, key material by name), VCS internals, setuid
binaries, files owned by another user, and **files a live process holds open**
— read from `/proc/*/fd`, because timestamps say an active VM image is untouched
and the open descriptor says otherwise.

Hard-linked files return `caution`, not a refusal: removing one of five links is
perfectly safe and frees *nothing*, so the reclaim estimate is forced to zero.
That is a dishonesty bug, not a safety bug, and it deserves a different answer.

**3. Staged is not freed, and the report says so.** This is the number most
tools in this category get wrong. Moving a file to the trash on the same
filesystem is a rename — the bytes have not moved and the disk is no emptier.

```
Staged in trash: 74.4 MB  |  Freed now: 0 B  |  Filesystem reports: -376.0 KB
  74.4 MB moved to the trash. That space is still on the volume — run
  `storageiq purge --batch 20260825T164700-cf6bdd` to release it, or restore
  the batch if something is missing.
```

Both figures are cross-checked against `statvfs` measured before and after, and
when prediction and measurement disagree by more than half, it says so instead
of quietly reporting the prediction.

Every action is journalled **before** it happens and updated after, so a process
killed mid-batch leaves a record of what it was in the middle of. `storageiq
undo <batch>` puts everything back.

---

## Installation

```bash
git clone https://github.com/<your-org>/storageiq.git
cd storageiq
./install.sh                 # or ./install.sh --with-agent
```

Python 3.9+ and `python3-venv`. `zstd` and `Pillow` are optional and the tool
says what it loses without them.

### The background agent (recommended)

```bash
storageiq agent --install
systemctl --user daemon-reload
systemctl --user enable --now storageiq-snapshot.timer   # daily capacity readings
systemctl --user enable --now storageiq-watch.service    # inotify access telemetry
```

**User units, not system units** — this watches one person's home directory and
writes to one person's state directory; requiring root for something that needs
no privileges would be the wrong scope. The timer sets `Persistent=true`, or a
laptop asleep at the scheduled hour silently drops that day's reading and the
forecast develops gaps exactly on the days the machine was not in use.

After a fortnight of snapshots, every forecast moves from *low* to *high*
confidence. The watcher is what makes staleness scoring real on a `relatime` or
`noatime` mount.

> If `inotify_add_watch` returns `ENOSPC`, that is the **watch limit**, not a
> full disk — each watched directory costs one and the default is often 8192.
> The error says so, along with `sudo sysctl fs.inotify.max_user_watches=262144`.

### The optional language model

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:3b        # or use any small instruct model you already have
```

If the configured model is missing but another is installed, that one is used —
telling someone who already has `llama3.2` pulled to download a second 2 GB
model, on the machine they came here to free space on, would be a poor joke.

---

## Usage

```bash
storageiq doctor                    # mounts, atime policy, reflink, model — and what each costs
storageiq scan ~                    # walk and analyse
storageiq report                    # re-print the last scan's findings
storageiq ask "big old installers"  # natural-language query
storageiq caches                    # OS and package caches, with the right command for each
storageiq plan --duplicates         # what a cleanup would do — nothing is touched
storageiq clean --commit            # carry it out (files go to the desktop trash)
storageiq batches                   # every cleanup, with its state
storageiq undo <batch>              # put one back
storageiq purge --batch <id> --yes  # the step that actually frees the bytes
storageiq trash                     # what is in the desktop trash and how old it is
storageiq serve                     # dashboard on http://127.0.0.1:8765
```

### Demo data

Scanning a real home directory during a demo is a gamble: you do not know what
is in it, and the numbers on screen are personal. This builds a tree where the
right answers are known in advance — five sets of byte-identical duplicates, a
photo stored three ways, document revisions, a hard-linked pair that must *not*
be reported as reclaimable, a `~/.ssh/id_rsa` that must be refused, and
timestamps spread over two years so the forecast has something real to fit.

```bash
python scripts/make_demo_data.py --dest ~/storageiq-demo
storageiq scan ~/storageiq-demo
```

---

## API

One process, one port; the dashboard is served from the same app.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | capability report — Linux, reflink, model |
| `POST` | `/api/scans` | start a scan (background, returns 202) |
| `GET` | `/api/scans/current` | phase and progress — poll this |
| `POST` | `/api/scans/cancel` | stop a running scan |
| `GET` | `/api/dashboard` | everything the UI needs, one round trip |
| `GET` | `/api/duplicates` · `/api/near-duplicates` | groups, largest waste first |
| `GET` | `/api/caches` | OS and user caches with reclamation commands |
| `POST` | `/api/ask` | natural-language query |
| `POST` | `/api/simulate` | how many days a given cleanup buys |
| `POST` | `/api/plan` | build a plan (`commit: false` by default) |
| `GET` | `/api/batches` · `POST .../undo` · `DELETE .../{id}` | history, reversal, purge |

`/api/simulate` takes **paths, never client-computed byte counts** — sizes are
resolved from the scan's own rows and repeated paths counted once, so a client
cannot disagree with what a cleanup will really recover.

---

## Tests

```bash
.venv/bin/pytest            # 149 tests, ~9 seconds, no network, no model
```

Every test is hermetic: a throwaway database, a synthetic tree, and an isolated
`XDG_DATA_HOME` so a "send to trash" in a test cannot land in the developer's
real desktop trash. The suite is organised around **failures that actually
happened**, not line coverage:

| File | What it pins down |
| --- | --- |
| `test_scanner.py` | metadata-only walk; **sparse files report their real allocation**; symlinks counted, never sized |
| `test_duplicates.py` | **hard links are never duplicates**; keeper stable across walk order; same-size-different-bytes must not match |
| `test_neardup.py` | **revisions of one document group**; unrelated ones do not; **clustering finds pairs at the full threshold** |
| `test_safety.py` | trash spec, name collisions, restore never clobbers; **purge refuses anything outside a trash directory**; guard deny-list |
| `test_ai.py` | category horizons; **noatime refuses to train**; **label leakage excluded**; declining series predicts no capacity date |
| `test_actions.py` | dry run touches nothing; **staged ≠ freed**; batch ids cannot collide; a failed archive leaves originals alone |
| `test_linuxfs.py` | `/proc/mounts` parsing incl. octal escapes; atime policy → confidence; OS cache detection under a prefix |
| `test_reflink.py` | every refusal path; **a failed clone leaves the target intact and no temp files** |
| `test_pipeline_api.py` | full scan end to end; **a failing analytic degrades the scan without losing it**; API containment and confirmation |

---

## Bugs this project shipped and then fixed

Each of these was found by measuring rather than reasoning, and each has a
regression test named after the symptom.

| Bug | Why it happened |
| --- | --- |
| **LSH banding found 8.6% of near-duplicate pairs** | Four 16-bit bands only detect pairs differing in ~3 bits; the thresholds in use were 12. A photo stored three ways produced no group while its pairwise distances sat plainly inside range. Replaced with exact all-pairs below 4,000 items (8M comparisons in 0.58 s). |
| **Text similarity threshold of 3 was asserted, not measured** | Against controls, light revisions land at 3–6 and unrelated documents at 25+. The "same template, different customer" case the comment worried about is at 25 — not just past 3. |
| **Sparse files reported as fully allocated** | The scanner substituted `st_size` when `st_blocks` was 0. But a sparse file reports 0 blocks *correctly* — the fallback turned a 50 GB image occupying nothing into a 50 GB reclaim estimate. |
| **Hard-link representative chosen by walk order** | Two runs over an unchanged disk nominated different survivors, telling the user to delete a different file each time. |
| **Cluster labels all landed in one quadrant** | They compared each cluster against the median *file*, so with 400 small files and 120 large ones a cluster of 41 KB source files scored as "large". |
| **Anomaly detector flagged a 615 MB month** | IsolationForest with `contamination="auto"` is too eager on a tight distribution. It now needs a modified z-score to confirm. |
| **Guard bypassable by symlink on macOS** | `realpath("/etc/hosts")` is `/private/etc/hosts`, which matched no deny-list entry. Linux was unaffected, which is why a test caught it and a person did not. |
| **"0 days until 90% full"** | Technically true when the threshold was crossed months ago, but it reads as a countdown that just expired. Different state, different sentence. |

---

## Known limitations

- **Reflink needs btrfs, XFS with `reflink=1`, or bcachefs.** On ext4 the tool
  falls back to trashing duplicates and says which it is doing.
- **Near-duplicate detection is exact below 4,000 candidates**, and uses banded
  LSH above it, where recall is partial. The stats report which ran.
- **A 10%-modified document is not matched.** Catching it would mean a threshold
  of 21 against an unrelated pair at 22, and one bit of margin is not a
  threshold.
- **The cold-prediction model needs history.** On a freshly installed machine it
  falls back to the category-horizon heuristic and says so.
- **Growth attribution sees only files that still exist.** Files created *and*
  deleted between scans are invisible, so it is the growth of what survived, not
  total churn.
- **Windows and macOS are not supported.** They install and run, and `doctor`
  reports exactly which features are inactive, but this is a Linux tool.

---

## Project layout

```
storageiq/
  cli.py             terminal interface — the primary one
  pipeline.py        scan orchestration; each phase degrades independently
  config.py          XDG-compliant paths, env > config.toml > default
  db.py              SQLite schema — plain SQL, user-inspectable
  agent.py           systemd timer + ctypes inotify watcher
  core/
    linuxfs.py       /proc/mounts, statvfs, /sys/block, atime policy
    scanner.py       metadata-only walk; apparent vs allocated size
    hashing.py       BLAKE2b digests + the byte-for-byte pre-flight
    duplicates.py    size → quick → full cascade; hard-link collapse
    neardup.py       dHash + SimHash near-duplicate clustering
    reflink.py       FICLONE copy-on-write dedup, probed not assumed
    trash.py         freedesktop.org Trash spec
    archive.py       verified tar.zst archiving
    oscaches.py      apt/dnf/pacman/journald/docker/snap detection
    protect.py       the deny-list that can only say no
    actions.py       planning, execution, undo journal
    categories.py    Linux-leaning file taxonomy
  ai/
    staleness.py     per-category horizons, atime-weighted
    coldpredict.py   supervised cold prediction, leakage-guarded
    forecast.py      backtest-selected growth model, capacity date
    anomaly.py       growth attribution + IsolationForest/MAD
    cluster.py       KMeans behaviour profiles, named from the data
    advisor.py       rule engine + constrained model rewriting
    nlquery.py       natural language → parameterised SQL
    llm.py           local Ollama client; failure is a return value
  api/server.py      FastAPI + static dashboard from one process
  web/               index.html, app.css, app.js — no build step
systemd/             user units for the timer and the watcher
scripts/             demo data generator
tests/               149 hermetic tests
```

---

## Team

- **Ojas Bayas**
- **Sakshi Doifode** ([Sakshi-3003](https://github.com/Sakshi-3003))

Built for the C-DAC hackathon, problem statement *"Integration of AI
Capabilities in the OS Ecosystem (Linux based) — AI-Powered Intelligent Storage
Optimizer for Linux OS"*.

MIT licensed.
