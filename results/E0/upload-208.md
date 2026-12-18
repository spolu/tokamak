# TCV scan · remaining 208 archives

Thank you, Antoine. We received all 48 original uploads. This bundle covers the [remaining 208 IDs](https://github.com/spolu/tokamak/blob/main/results/E0/remaining-run-ids.txt) only (62.94 TB). No need to resend anything.

Use Python 3.9+ on a transfer host with direct HTTPS access. No installation or cloud credentials required. Extract into a fresh directory and keep `tickets/` beside `upload.py`.

```sh
umask 077
tar -xzf upload-208-private.tar.gz
cd upload-208
```

One original archive:

```sh
python3 upload.py /path/to/gkeyll_tcv_miller_scan_00000.tar
```

Or process the entire list, four at a time:

```sh
ARCHIVE_DIR="/path/to/original/tars"
xargs -P 4 -I '{}' python3 upload.py "$ARCHIVE_DIR/{}" < archives.txt
```

Adjust `-P` to the transfer host's limits. Each process uses about 1 GiB of buffers and up to two concurrent HTTPS transfers. Keep the original names and bytes. Never run two uploads for the same archive at once.

After an interruption, wait for the previous processes to exit and rerun the same command. Completed files are skipped. Partial files are reread to verify checksums, but only missing parts are sent. If a ticket expires or a size check fails, send us the filename and error, not the ticket. Keep the bundle private.
