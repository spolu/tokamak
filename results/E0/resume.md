# E0 · Restart tests, 15 December 2026

**Resume worked on a disk-backed NERSC test file, not on the public HPSS archive.** A way to finish pilot run `00220` without replaying 178 GB is to have an authorized NERSC user stage the last **19.43 GB** plus a checksum. The local join is tested. We have not received that file or verified HSI partial reads at NERSC. No real pilot archive is complete.

## Local HTTP evidence

Anonymous GETs from one Mac, one at a time, with curl 8.7.1, HTTP/1.1 and `Accept-Encoding: identity`. The first two range probes offered HTTP/2; the server selected HTTP/1.1. We kept at most 16 KiB of archive payload. We did not open or modify the cloud partials.

| Resource on `portal.nersc.gov` | Request | Result |
|---|---|---|
| [HPSS parameter table](https://portal.nersc.gov/archive/home/a/ah1032/www/gkeyll_tcv_miller_scan/parameter_table.txt) | `bytes=4096-`, `bytes=1024-1535`, `bytes=-512` | Three 200s. Each body exactly matched the entire frozen 7,965-byte table, not the requested slice. |
| Same table | `curl -C -` from 4,096 bytes | Sent `Range: bytes=4096-`; HTTP 200, curl error 33, original partial unchanged. |
| [HPSS directory](https://portal.nersc.gov/archive/home/a/ah1032/www/gkeyll_tcv_miller_scan/) → `gkeyll_tcv_miller_scan_00220.tar` | `bytes=178315910144-178315914239` (4 KiB) | HTTP 200, chunked, no `Content-Range`. The first 512 bytes decoded as the tar's **root directory**. Curl stopped at the 16 KiB safety cap (error 63). |
| Same tar | `curl -C -` on a disposable copy of those 16 KiB | Sent `Range: bytes=16384-`; HTTP 200, curl error 33, no bytes appended. |
| [CFS control](https://portal.nersc.gov/cfs/nstaff/cookbg/public/services/science-gateways.html) | `bytes=1024-1535` | HTTP 206, correct `Content-Range`; all 512 bytes matched the independent full GET. |
| Same control | `curl -C -` from 4,096 bytes | HTTP 206, `Content-Range: bytes 4096-126062/126063`. Appended 121,967 bytes. All 126,063 bytes matched the independent GET. |

This distinguishes the two routes on the same host, not a general guarantee for CFS. Switching clients or splitting requests cannot save transfer bytes if the server responds from zero. The [recovery command](../../e0/recover.py) now accepts `--require-range` to reject a full 200 response before streaming its body. The default still permits a full checked replay; **neither option enables server-side seeking**. No more tape requests are scheduled.

## Smallest useful request to the data owner

For the previously checked Paris prefix of `00220`, take a 512-byte-aligned offset at least 8 MiB before the cut. Use **zero-based bytes**, not tar records or a count of megabytes:

| Quantity | Bytes |
|---|---:|
| Listed archive size | 197,744,800,256 |
| Saved prefix | 178,324,299,154 |
| Source offset | 178,315,910,144 |
| Overlap to compare | 8,389,010 |
| Missing bytes | 19,420,501,102 |
| Tail to stage, including overlap | 19,428,890,112 |

The [HPSS HSI reference, §19.32](https://hpss-collaboration.org/wp-content/uploads/2023/09/HSIHTAR_11.3_Reference_Manual.pdf) documents `get -O source_offset:destination_offset:length`. This is **not** an anonymous HTTP option. For the owner or an authorized collaborator, if supported locally, in a fresh private staging directory with enough space:

```sh
set -eu
umask 077
src=/home/a/ah1032/www/gkeyll_tcv_miller_scan/gkeyll_tcv_miller_scan_00220.tar
out=00220.tail
test ! -e "$out" && test ! -L "$out" || exit 1
hsi "get -O 178315910144:0:19428890112 $out : $src"
test "$(wc -c < "$out")" -eq 19428890112
sha256sum "$out"
```

If the original tar already exists on disk, `tail -c 19428890112 /path/to/original.tar > 00220.tail` in a fresh directory gives the same slice. This reduces bytes to share externally, not necessarily tape staging or internal I/O. Share the file through an approved [CFS guest collection](https://docs.nersc.gov/filesystems/sharing/#sharing-data-outside-of-nersc) and send its checksum separately. If available, also supply the original whole-archive checksum. [NERSC recommends two-stage transfers](https://docs.nersc.gov/filesystems/HPSS-best-practices/#use-globus-to-access-hpss-data-remotely); [direct HPSS Globus transfers cannot resume](https://docs.nersc.gov/services/globus/#globus-transfers-and-the-hpss-tape-archive).

## Offline join, only after receiving the tail

On the worker holding the **Paris** prefix, not the shorter Los Angeles prefix, after restoring and inspecting the disk:

```sh
uv run --locked python -m e0.recover 00220 PRIVATE_TAPE 178324299154 "$PREFIX_SHA256" \
  --staged-tail PRIVATE_STAGING/00220.tail "$SENDER_TAIL_SHA256"
```

This mode makes no network request. It checks the saved prefix against its pre-existing digest, validates the tail length, terminator and sender digest, compares all overlapping bytes, then appends only the missing region. It rechecks both regions on disk and records the whole-file SHA-256. A successful join establishes consistency with those inputs, not independent source authenticity. Compare against a source checksum if supplied, and still run the full catalog and scientific review.

[Offline tests](../../tests/test_recover.py) reconstructed a synthetic tar byte for byte across a non-block-aligned interruption and read its member back. Wrong length, invalid ending, bad checksum and disagreement in the last 402 overlap bytes all left the prefix unchanged. No private samples, logs, digests or archive contents are committed.
