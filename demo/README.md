# Recording the demo

The demo video is generated, not screen-captured, and every line of terminal
output in it was really produced by StorageIQ — running inside a Linux
container, because the kernel interfaces this project is built on (`/proc/mounts`,
per-mount atime policy, `FICLONE`, `inotify`, the APT cache) do not exist on a
macOS or Windows host. Recording on a developer laptop would show `doctor`
correctly reporting that all of them are inactive, which is honest and useless.

## Pipeline

```
demo/Dockerfile        a real Debian environment: APT cache kept, pip cache kept
demo/ansi2html.py      converts captured ANSI (colours and all) into HTML
demo/build_pages.py    builds the title card, terminal playback and closing card
demo/record.py         drives Playwright, records one continuous take, encodes MP4
```

The recording is a single browser context that navigates: generated terminal
playback → the live dashboard served by the container → closing card. Playwright
records across navigations, so it is one take rather than stitched clips. The
dashboard section is genuinely driven — checkboxes are ticked, a question is
typed — because the thing worth showing is the forecast deadline moving when a
cleanup is selected.

## Reproducing it

```bash
pip install playwright imageio imageio-ffmpeg && python -m playwright install chromium

docker build -f demo/Dockerfile -t storageiq-demo .

# Capture real command output from inside Linux.
mkdir -p /tmp/siq-cap
docker run --rm -m 2g -v /tmp/siq-cap:/out storageiq-demo bash -c '
  apt-get install -y --no-install-recommends vim-tiny git curl >/dev/null 2>&1
  python /app/scripts/make_demo_data.py --dest /data/home --scale 1.0 >/dev/null
  storageiq doctor  > /out/01-doctor.ansi 2>&1
  storageiq scan /data/home --quiet > /out/02-scan.ansi 2>&1
  # ... see the chapter list in build_pages.py
'

# Serve the dashboard from a mount sized so capacity pressure is real.
docker run -d --name siqserve -p 8765:8765 \
  --mount type=tmpfs,destination=/data,tmpfs-size=620m storageiq-demo bash -c '
  python /app/scripts/make_demo_data.py --dest /data/home --scale 1.0 >/dev/null
  storageiq scan /data/home --quiet >/dev/null
  storageiq serve --host 0.0.0.0 --port 8765'

python demo/build_pages.py --captures /tmp/siq-cap --out /tmp/siq-pages
python demo/record.py --pages /tmp/siq-pages --out docs/storageiq-demo.mp4
```

The tmpfs matters: the container's overlay filesystem is essentially empty, so
scanning it produces a 0.4% gauge and a forecast with no capacity date. A
620 MB mount holding the 415 MB demo tree puts the volume at 67% and gives the
forecast something real to project against.
