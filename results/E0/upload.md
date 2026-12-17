# Gkeyll TCV Miller scan · upload guide for Antoine

Thank you for helping with the [TCV scan](https://doi.org/10.5281/zenodo.20146930). We need the **original, unmodified tar files** for 32 training runs. Please start with the eight pilots if possible. They are part of the 32, not eight extra files. We do not need validation or test runs.

Use an authorized transfer host with Python 3.9+ and outbound HTTPS access to Scaleway in Paris. No package installation, cloud account or API key is needed. The script reads ordinary files on disk, not HPSS tape paths or public download URLs. If necessary, stage one archive or a small batch at a time using your site's approved tools.

## 1. Check the connection

In a private directory, put [upload_train32.py](https://raw.githubusercontent.com/spolu/tokamak/084b7e0b6cc6acaafd935391b49d4a3785aac846/e0/upload_train32.py) alongside the **private** `train32.ticket.gz` supplied separately. If you received the handoff bundle, extract it first and use the files in its directory. Do not unpack the ticket itself.

```sh
umask 077
chmod 600 train32.ticket.gz
python3 -I upload_train32.py --probe --ticket train32.ticket.gz --only 00192
python3 -I upload_train32.py --list
```

The probe checks existing parts without uploading. An empty first slot shows `00192 0/437 parts stored`. The list prints the 32 filenames in upload order with exact byte counts. Both commands can be run before staging data.

**Keep the ticket private.** It contains signed links for these specific archives and checksums, including the ability to replace unfinished parts. Do not post it in a repository, shared directory, support ticket or public log. Use only a ticket received directly from the recipient. The script prints the destination and expiry in UTC.

## 2. Upload

Set `SRC` to the directory containing files such as `gkeyll_tcv_miller_scan_00192.tar`. Do not unpack, recompress, rename or rebuild them. The destination expects the exact published bytes.

```sh
SRC=/path/to/original/tars
# Optional, offline: check size, tar root and terminator for one file.
python3 -I upload_train32.py --check --source "$SRC" --only 00192

# All 32 files, in order, one archive at a time.
python3 -I upload_train32.py --upload --source "$SRC" --ticket train32.ticket.gz
```

**If only some files are staged**, use the same upload command with one of these options instead:

| Option | Selection | Size |
|---|---|---:|
| `--only 00192` | One file; more five-digit IDs can follow, separated by spaces | 234.58 GB |
| `--train8` | 00192–00195 and 00220–00223 | 1.783 TB |
| `--remaining` | 00036–00039, 00056–00059, 00072–00075, 00084–00087 and 00140–00147 | 8.295 TB |
| No selection | Train8 then the other 24 | 10.078 TB |

For example, to send just these two files:

```sh
python3 -I upload_train32.py --upload --source "$SRC" --ticket train32.ticket.gz --only 00220 00221
```

The default is two parallel 512 MiB parts **within one file**. Allow about 1 GiB of buffers plus Python overhead. Use `--jobs 1` for less memory or `--jobs 4` if permitted. No second archive copy is created. Do not run two uploaders on the same ID or change a file during transfer.

## 3. Resume and confirm

- **Interrupted?** Rerun the same command with the same files. No local checkpoint is needed. The script rereads the source for hashing, checks the size and MD5 of each stored part, and sends only missing parts. Completed archives at the expected length with a checksum file are skipped. Use `--only` if earlier files are no longer staged.
- **Expired?** Ask for a replacement ticket. It can reuse unfinished sessions. Do not start a new bucket or retry with personal cloud credentials.
- **Size, tar or checksum mismatch?** Stop and send the run ID and short error message, not the ticket. Do not truncate or pad data.
- **Done?** Each new completed upload prints its SHA-256 and stores a matching `.sha256` file. Please tell us which IDs finished and retain the originals until we confirm an independent readback. A multipart ETag is not a whole-file checksum.

```sh
python3 -I upload_train32.py --probe --ticket train32.ticket.gz
```

This is private staging for scientific, non-commercial work. [Dataset source and usage terms](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/SCANDATA.md).
