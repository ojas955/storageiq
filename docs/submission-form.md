# Submission form — field-by-field text

Copy each block into the matching field on the SSM portal.
Attachments: `docs/architecture.png` (110 KB) and `docs/StorageIQ.pdf` (269 KB).

---

## Title

```
StorageIQ — AI-Powered Intelligent Storage Optimizer for Linux
```

---

## Problem Statement

```
Linux systems fill up, and the tools available to diagnose it answer the wrong
question. They draw a treemap of what is large right now, which tells a user
what they already know. They cannot say when the volume will be full, what put
it there, or what a given cleanup would actually buy.

Worse, on Linux the standard approach rests on a timestamp the kernel has
largely stopped maintaining. Almost every mount runs with relatime, where
st_atime is only refreshed when it is already more than 24 hours stale or older
than mtime; flash-conscious systems run noatime, where it never moves at all and
the field still holds a plausible-looking value. Every "unused files" heuristic
built on that timestamp inherits its unreliability without reporting it.

The largest reclaimable space on a real system is also invisible to a file
walker: package manager caches, the systemd journal, container layers,
superseded snap revisions and old kernels with their module trees. A generic
scanner sees ordinary files there and, at best, offers to delete them — which
corrupts APT's index or a container image store, because each of those
subsystems has its own correct reclamation command.

Finally, the tools that do act are not honest about the result. Moving a file to
the trash on the same filesystem is a rename: the bytes have not moved and the
disk is no emptier. Reporting that as "12 GB reclaimed" misleads the person who
is trying to install something.
```

---

## Objective

```
Build a storage optimizer that is genuinely part of the Linux operating system
rather than a portable file browser that happens to run on it, and that is
honest about every number it reports.

Concretely:

1. Analyse file usage from metadata alone, scoring dormancy against per-category
   horizons and weighting the result by how far the mount's atime policy can
   actually be trusted.
2. Identify duplicate files through a cheap-to-expensive cascade that collapses
   hard links first, and identify near-duplicates — photo bursts, re-encodes,
   document revisions — that exact hashing is structurally blind to.
3. Predict future storage needs with a model chosen by holdout backtest, and
   turn that prediction into a date the user can plan against rather than a
   trend line.
4. Recommend cleanup and archiving where every byte figure is computed
   deterministically in Python, with a local language model restricted to work
   it cannot corrupt.
5. Never destroy data. Dry run by default, a deny-list that can only refuse, the
   freedesktop.org trash, and an undo journal written before each action.
```

---

## Description

```
StorageIQ walks a directory reading metadata only — not one byte of file content
— recording both apparent size (st_size) and allocated size (st_blocks * 512),
because on Linux those routinely disagree on sparse images, btrfs-compressed
data and extents already shared by a reflink. Every reclaim figure uses the
allocated number.

Duplicate detection runs a four-stage cascade: collapse hard links by
(st_dev, st_ino), group by exact size, take a BLAKE2b digest of head + tail +
size, then a full digest only for the survivors, with a byte-for-byte
verification before anything irreversible. Near-duplicates are found separately
with dHash over a 9x8 greyscale downscale for images and SimHash over word
4-grams for documents.

Forecasting has two history sources. Measured statvfs snapshots collected by a
systemd timer are preferred once four distinct days exist; before that, the
growth curve is reconstructed from a single scan's creation timestamps and
anchored to measured disk usage. Linear, damped and quadratic candidates are
compared by fitting on the earlier part of the series and scoring on the part
they never saw.

Recommendations come from a deterministic rule engine that owns every number:
duplicate waste, cold-category totals, OS cache sizes, capacity pressure.
Regenerable data is offered for removal; user data is offered for archiving into
a tar.zst that is verified by read-back before the originals are released.

The tool ships three interfaces from one process — a CLI, a REST API, and a
dashboard written in plain HTML, CSS and hand-generated SVG with no bundler, no
npm and no CDN, so it works on an air-gapped server. Everything runs locally;
there are no accounts, no API keys and no network calls.
```

---

## Novelty

```
1. The atime policy is read and turned into a number. StorageIQ parses
   /proc/mounts, converts the mount's atime option into a confidence weight
   (strictatime 1.00, relatime 0.75, noatime 0.00), and blends atime with mtime
   by that weight rather than picking one. Under noatime the supervised model
   refuses to train at all, because its labels would encode the mount option
   instead of the user's behaviour. We know of no other tool in this category
   that treats its primary input as a measurement with an error bar.

2. Duplicates are reclaimed without being deleted. On btrfs, XFS with
   reflink=1 and bcachefs, the FICLONE ioctl makes two independent inodes share
   physical extents. Deleting four of five copies returns the bytes and leaves
   one working path; reflinking them returns the same bytes and leaves all five.
   Capability is probed by performing a real clone in the target directory,
   because checking the filesystem name is wrong on XFS, where reflink is a
   mkfs-time feature.

3. Cold-file prediction is self-supervised from an elapsed window, with an
   explicit leakage guard. Labels come from T0 = now - 90 days: every file that
   existed then either was or was not touched since. The obvious implementation
   leaks — "days since modification" is negative at T0 for a file modified
   inside the window, and clamping it to zero hands the model the answer — so
   training is restricted to files with mtime <= T0.

4. Near-duplicate detection at all. Exact hashing cannot see a photo burst or a
   document revision; one changed EXIF field and the digests share nothing.

5. Package-manager-aware reclamation. The tool identifies APT, DNF, pacman,
   journald, Docker/Podman, snap, flatpak and kernel-module space, and hands
   over the correct command for each instead of deleting files out from under
   another tool's database.
```

---

## Innovation

```
1. Cleanup is tied to a deadline. "Reclaim 12 GB" is not a decision anyone can
   act on; "your volume reaches 90% on 5 November, and this moves it to 15
   January" is. Ticking a recommendation re-runs the forecast with those bytes
   removed and draws a second dashed line on the chart. The modelling assumption
   is stated rather than hidden: a cleanup shifts the level of the curve, not
   its slope.

2. Growth is attributed, not just displayed. Bucketing file origin timestamps by
   month and top-level folder answers the question a full disk actually raises —
   "my drive gained 40 GB this year, what did that?" — and an IsolationForest
   confirmed by a modified z-score turns it into a sentence: "2026-02: 11.0 GB
   arrived, mostly in Downloads (disk_image)."

3. Honest accounting as a design constraint. Staged and freed are reported
   separately, both cross-checked against statvfs measured before and after, and
   when prediction and measurement disagree by more than half the tool says so
   instead of quietly reporting the prediction.

4. The language model was demoted based on measurement. Asked to rephrase
   findings, a 3B model turned the fragment "Large on Android projects" into "a
   large file called Large", and turned a duplicate finding into "we recommend
   deleting one copy" where three of four copies were redundant — a wrong
   instruction with entirely correct numbers, which a numeric quality gate
   cannot catch. Rewriting is now restricted and opt-in; the model stays fully
   enabled for natural-language queries, where its output is validated field by
   field against a whitelist and cannot corrupt a finding.

5. Safety inverted from the usual convention. Destructive work requires
   --commit rather than offering --dry-run, so the safe mode is the one you get
   by forgetting the flag. A deny-list runs after all the scoring and can only
   refuse — including files a live process holds open, read from /proc/*/fd,
   because timestamps say an active VM image is untouched and the open file
   descriptor says otherwise.

6. Eight bugs were found by measuring rather than reasoning, each with a
   regression test named after the symptom — including an LSH scheme that was
   silently finding only 8.6% of near-duplicate pairs, and a similarity
   threshold that had been asserted in a comment rather than calibrated.
```

---

## Data Set Used (optional)

```
No external dataset. The filesystem being analysed is the data.

The supervised component is self-supervised from the machine's own history: at
T0 = now - 90 days, every file that already existed has a known outcome over the
window that followed, and that outcome is the training label. No labelled corpus
is downloaded, and no user data ever leaves the machine.

For reproducible demonstration and testing, scripts/make_demo_data.py generates
a synthetic tree with known ground truth — five sets of byte-identical
duplicates, one photograph stored three ways, four revisions of one document, a
hard-linked pair that must NOT be reported as reclaimable, an ~/.ssh/id_rsa that
must be refused, and timestamps spread over two years so the forecast has real
structure to fit.
```

---

## Tech Stack

```
Language:      Python 3.9+

ML / stats:    scikit-learn (HistGradientBoostingClassifier for cold-file
               prediction, IsolationForest for growth anomalies, KMeans with
               silhouette selection for behaviour profiles, permutation
               importance), NumPy (polynomial fitting, backtest selection)

Language model: Ollama running locally over loopback (qwen2.5:3b by default,
               any small instruct model accepted), schema-constrained decoding

Storage:       SQLite via stdlib sqlite3 in WAL mode — no ORM, so the state
               database stays a user-inspectable artefact

Backend:       FastAPI, Uvicorn, Pydantic

Frontend:      Hand-written HTML, CSS and SVG. No bundler, no npm, no CDN —
               the dashboard works on an air-gapped server

CLI:           argparse, rich

Linux kernel:  /proc/mounts, /proc/*/fd, /sys/block/*/queue/rotational,
               statvfs, ioctl FICLONE (copy-on-write dedup), inotify via
               ctypes, systemd user units and timers, freedesktop.org Trash
               specification, XDG Base Directory specification

Compression:   zstd (tar.zst archives), stdlib tarfile/lzma fallback

Optional:      Pillow for perceptual image hashing

Testing:       pytest — 149 hermetic tests, no network, no model required
```

---

## Model Type

```
Open Source Model
```

Open-source models throughout: scikit-learn for the statistical and supervised
layers, and Ollama serving an open-weight instruct model (qwen2.5:3b or
llama3.2:3b) locally over loopback for the natural-language layer. No proprietary
or hosted model is used anywhere, and the application is fully functional with no
language model installed at all.

---

## Deployment Link (optional)

```
Not applicable — StorageIQ analyses the filesystem of the machine it runs on and
uses Linux kernel interfaces (FICLONE, inotify, /proc, systemd) that a hosted
demo cannot meaningfully exercise. It installs and runs locally in one command:

    ./install.sh && .venv/bin/storageiq scan ~ && .venv/bin/storageiq serve
```

---

## GitHub Link

```
https://github.com/<your-account>/storageiq
```

---

## Demo Video

A 2:00 video is committed at `docs/storageiq-demo.mp4` (3.9 MB, 1280x720, H.264).

**Upload it to YouTube yourself and set visibility to "Unlisted"**, then paste
the link into the form — the portal asks for a URL, not a file.

Suggested title and description:

```
StorageIQ — AI-Powered Intelligent Storage Optimizer for Linux (C-DAC Hackathon)
```

```
StorageIQ analyses file usage, finds duplicate and near-duplicate files,
forecasts when a volume will fill, and recommends cleanup and archiving —
built around Linux kernel interfaces rather than on top of a portable file walk.

Recorded inside a Linux container. Every line of terminal output is real.

00:00  Title
00:05  storageiq doctor — /proc/mounts, relatime detected as a confidence weight
00:14  storageiq scan — metadata-only walk, duplicates, dormancy, capacity deadline
00:33  storageiq ask — natural language, parsed locally with no model required
00:43  storageiq caches — APT and pip caches, each with its correct command
00:52  storageiq plan / clean — staged is not freed, and the report says so
01:08  Dashboard — ticking a cleanup moves the 90% capacity deadline by 141 days
01:45  Natural-language query against the live scan
01:55  Close

Team: Ojas Bayas, Sakshi Doifode. MIT licensed.
```

---

## Demo Video — what the recording shows

1. `storageiq doctor` — mounts, atime policy per mount, reflink capability,
   whether a local model was found. Point out a `relatime` mount and its 0.75
   confidence.
2. `python scripts/make_demo_data.py --dest ~/storageiq-demo` — say out loud
   what the known answers are.
3. `storageiq scan ~/storageiq-demo` — watch the phases; land on the
   recommendations.
4. `storageiq ask "big videos I haven't watched in a year"` — show the
   interpretation line above the results.
5. `storageiq caches` — the package-manager findings and their commands.
6. `storageiq serve` — tick a recommendation, watch the forecast deadline move.
7. `storageiq plan --duplicates` then `clean --commit` — read the staged vs
   freed line aloud, then `storageiq undo <batch>` to put it all back.
