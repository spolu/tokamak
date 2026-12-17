# Gkeyll TCV Miller scan · upload guide for Antoine

Thank you for helping with the [TCV scan](https://doi.org/10.5281/zenodo.20146930). Could you upload the 48 original tar archives listed below? Any order is fine. **One command uploads one archive.**

## Upload

Extract the private bundle on an authorized Linux or macOS transfer host with Python 3.9+ and direct outbound HTTPS. Keep `upload.ticket.gz` beside `upload.py`. No installation, cloud account or API key is needed.

```sh
umask 077
tar -xzf upload-private.tar.gz
cd upload
python3 upload.py /path/to/gkeyll_tcv_miller_scan_00036.tar
```

Replace the example path with the path to **one original file on disk**. Keep the original filename and contents. If the file is on tape, stage it to disk first.

Every 10 seconds the script shows confirmed progress, average upload speed and estimated time remaining:

```text
00036.tar  42.3%  150.4/355.6 GB  87.2 MB/s  ETA 39m14s
```

Progress advances when the server confirms a part (normally 512 MiB). Previously stored parts count toward progress, not speed. Speed and ETA show `--` until the first new part is confirmed.

- Run separate commands for different files in parallel if you like. Allow about 1 GiB of buffers per process. Do not start two uploads of the same archive.
- If interrupted, rerun the same command. It rereads the source to verify checksums but uploads only missing parts. Completed files at the expected size with a checksum file are skipped.
- Keep the ticket private. If it expires, ask for a replacement. For a checksum or size mismatch, send us the filename and error message, not the ticket.
- Each completed upload prints a SHA-256 digest. Please retain the originals until we confirm receipt.

## Requested archives

[Plain text list](archives.txt) · one filename per line · 14.705 TB total.

```text
gkeyll_tcv_miller_scan_00036.tar
gkeyll_tcv_miller_scan_00037.tar
gkeyll_tcv_miller_scan_00038.tar
gkeyll_tcv_miller_scan_00039.tar
gkeyll_tcv_miller_scan_00044.tar
gkeyll_tcv_miller_scan_00045.tar
gkeyll_tcv_miller_scan_00046.tar
gkeyll_tcv_miller_scan_00047.tar
gkeyll_tcv_miller_scan_00048.tar
gkeyll_tcv_miller_scan_00049.tar
gkeyll_tcv_miller_scan_00050.tar
gkeyll_tcv_miller_scan_00051.tar
gkeyll_tcv_miller_scan_00056.tar
gkeyll_tcv_miller_scan_00057.tar
gkeyll_tcv_miller_scan_00058.tar
gkeyll_tcv_miller_scan_00059.tar
gkeyll_tcv_miller_scan_00072.tar
gkeyll_tcv_miller_scan_00073.tar
gkeyll_tcv_miller_scan_00074.tar
gkeyll_tcv_miller_scan_00075.tar
gkeyll_tcv_miller_scan_00084.tar
gkeyll_tcv_miller_scan_00085.tar
gkeyll_tcv_miller_scan_00086.tar
gkeyll_tcv_miller_scan_00087.tar
gkeyll_tcv_miller_scan_00140.tar
gkeyll_tcv_miller_scan_00141.tar
gkeyll_tcv_miller_scan_00142.tar
gkeyll_tcv_miller_scan_00143.tar
gkeyll_tcv_miller_scan_00144.tar
gkeyll_tcv_miller_scan_00145.tar
gkeyll_tcv_miller_scan_00146.tar
gkeyll_tcv_miller_scan_00147.tar
gkeyll_tcv_miller_scan_00192.tar
gkeyll_tcv_miller_scan_00193.tar
gkeyll_tcv_miller_scan_00194.tar
gkeyll_tcv_miller_scan_00195.tar
gkeyll_tcv_miller_scan_00220.tar
gkeyll_tcv_miller_scan_00221.tar
gkeyll_tcv_miller_scan_00222.tar
gkeyll_tcv_miller_scan_00223.tar
gkeyll_tcv_miller_scan_00224.tar
gkeyll_tcv_miller_scan_00225.tar
gkeyll_tcv_miller_scan_00226.tar
gkeyll_tcv_miller_scan_00227.tar
gkeyll_tcv_miller_scan_00252.tar
gkeyll_tcv_miller_scan_00253.tar
gkeyll_tcv_miller_scan_00254.tar
gkeyll_tcv_miller_scan_00255.tar
```

Private staging for scientific, non-commercial work. [Dataset source and usage terms](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/SCANDATA.md).
