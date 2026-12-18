# E0 · acquisition and processing costs

## All 48 verified · 18 December, 15:03 CET

[Train32 and validation](train32.md) are complete. The last 13 runs (six training, seven validation) processed 3,505,292,996,608 bytes into 41.41 GB of bundles. Four PRO2-S and nine BASIC3 workers used 4,162 GB of temporary 15K storage. Creation to deletion: median 42.9 min, maximum 58.2 min. Elapsed to full web verification: 58.4 min. Estimated **€2.35** before tax (€1.82 compute and IPv4, €0.53 disks). This counts both boot intervals of [00255](exports.md#validation-00255--mpi-restart), with the original deadline, disks and archive. No second download.

The 40 post-pilot jobs cost about **€10.32**, including their dedicated storage. This excludes acquisition, earlier pilot infrastructure, restart experiments, ongoing object storage and external downloads. All 40 workers, their 80 disks and temporary IPs were removed. The eight pilot workers and their 16 disks were also deleted after durable readback. Earlier entries below describe the resource state at each checkpoint.

| Retained data | GB (decimal) | Estimated € / 730 h |
|---|---:|---:|
| Private One Zone · 48 originals | 14,705.13 | 118.08 |
| Public Standard Multi-AZ · 1,680 objects | 177.88 | 2.86 |

The three bundles occupy 19.846 GB core, 72.637 GB extended and 84.670 GB kinetic. [Paris pricing](https://www.scaleway.com/en/pricing/storage/): €0.000011 and €0.000022 per GB-hour respectively, before tax. Additional archive uploads, incomplete multipart storage and external downloads are separate.

## First 27 additional runs · 18 December, 13:13 CET

18 training and 9 validation runs passed archive checks, export audits and full object readback. 9.417 TB in, 114.66 GB across three bundles out. All 27 temporary workers, 54 disks and temporary IPs were removed. Creation to deletion: median 62.3 min, maximum 72.2 min. Total elapsed: 82.6 min. Estimated **€7.97** before tax (€6.26 compute and IPs, €1.71 disks). At this checkpoint the remaining 6 training and 7 validation runs were deferred.

Including train8, the first 35 runs reduced **11.20 TB to 135.74 GB** of bundles (82.5× smaller), or 136.29 GB with evidence and manifests. [Paris storage](https://www.scaleway.com/en/pricing/storage/) per 730 hours: €2.19 for these Multi-AZ exports and €118 for all 48 original archives in One Zone. At the same rate the 240 non-test originals would cost €585/month, all 256 €623/month. Excludes tax and external downloads.

## Durable pilot copy · 18 December, 11:45 CET

The eight pilot disks were mounted read-only. Copying their three bundles and supporting evidence added about €0.03 compute and temporary IPv4. All 272 objects (21,179,357,387 bytes including audit and reference files) passed full SHA-256 readback. Eight additional [completion manifests](exports.md) were verified. All pilot machines then stopped, protection restored and addresses released; their disks were not deleted. Paris Standard Multi-AZ at €0.000022/GB/h costs about €0.34 per 730 hours for this copy, separate from the original archives.

## Pilot complete · 18 December, 11:08 CET

[All eight pilot exports passed review](train8.md). From the first worker start at 09:43 to the supplemental checks at 11:08 took about 85 minutes. Estimated incremental compute and temporary IPv4 cost **€1.27** before tax, excluding storage. This includes both guarded recoveries. A service restart also interrupted 00195 before reduction; it resumed from its verified local capture without another object download. All eight CPU workers are stopped, protected and without public IPs. The private exports remain on their persistent volumes.

The author-assisted transfer finished at 11:05 CET: 48 archives, 14.705 TB, all expected lengths and checksum files present, no open multipart uploads. Only the pilots have been read back in full. Storage charges continue while the workers are stopped.

## Object Storage → eight CPU workers · 18 December, 09:58 CET

**The 32 training archives are staged, not yet accepted.** All eight pilot workers began checking private Paris objects at 09:44–09:45 CET. The [stager](../../e0/stage.py) downloads each object in pinned ranges, computes its SHA-256 in order, compares the retained prefix to its earlier digest and writes only the missing suffix. A separate disk pass checks the combined bytes against the sender's SHA-256. The eight captures require **890.44 GB** of new local archive bytes in addition to the retained 892.55 GB, not another 1.78 TB of local space. The full objects still cross the network.

- **2.29 GB/s combined** during the five-minute overlap 09:47–09:52. Interpolate the ordered byte counters at both endpoints. Individual rates: 196–338 MB/s. These are ingress rates, not completed export throughput. No extrapolation to 24 workers yet.
- At 09:53:02 a service restart during an unattended upgrade interrupted 00193. Its exclusive claim prevented an automatic rerun. Inspection confirmed a zero-length suffix and the existing 203.58 GB prefix. A local handoff error closed the inspection lease before transfer. A new guarded read began at 09:57:39 under the original deadline. Preserve the earlier receipts; never count repeated traffic as added coverage.
- Seven PRO2-S and one DEV1-L with temporary IPv4s cost **€1.6465 per concurrent hour** before tax, excluding storage. The existing eight disk pairs cost €10.73/day even when stopped. At €0.000011/GB/h, the 48 original archives would add **€3.88/day** once all staged. Incomplete multipart parts also consume storage. No raw-data deletion is assumed.

[Plan and review gates](PLAN.md) · [Upload guide](upload.md). Processing remains restricted to train8, then the 24 additions after scientific review. These estimates are separate from the [restart experiment](../E0-noise-floor/README.md#collection-and-cost).

## Last serial tape pass · 17 December, 17:26 CET

Five workers ran sequentially, skipping three pilots with more than 150 GB retained. Four archive GETs, no retries. **00192 added 109.47 GB** and ended at 188.29 GB (80.27%) at 15:55:03 CET. No other run gained bytes. The five unique prefixes totaled **892.55 GB (50.06%)**, still zero complete tapes. The leases totaled 4.045 worker-hours, approximately **€0.75** compute and IPv4. All five closed before object staging began.

## Historical checkpoint · 16 December, 12:27 CET

**Train8 → train32 only.** 783.07 GB saved (43.92% of train8). Five partial archives, three without payload, **0/8 complete**. All eight Paris workers stopped, protected and without public IPs. Estimated spend through this checkpoint: **€27.30 + US$1.27** before tax. The next phase adds only the 24 missing training runs, not validation or train64. The broader scenarios below are for planning only. No validation or test data inspected. [Protocol](../../PROTOCOL.md) · [Data attribution and usage](README.md) · [Estimator](../../e0/estimate.py)

## Second metadata failure across eight workers · 16 December, 12:27 CET (11:27 UTC)

**Across both sessions, the workers failed 48 of 48 parameter-table checks and issued zero archive requests.** The local check reported an HPSS login failure at 11:17, then returned the exact table at 11:33. All eight workers reverified their starting files and received the same 11:55:06 start time. None could retrieve the expected table at 11:54, 12:09 or 12:25. The logs do not establish whether the difference came from timing, client, location or gateway behavior.

The second session cost ~€1.45 for compute and IPv4. All eight terminal checkpoint lengths and hashes matched their starting values. The inventories were unchanged. The last lease closed at 12:27:30; we verified all workers stopped, protected and without public IPs. Check gateway health locally before spending more compute: a single successful local check has twice failed to predict availability at the scheduled start.

## Eight parallel workers · 16 December, 11:03 CET (10:03 UTC)

**Three rounds of remote metadata checks failed on all eight workers. No archive GETs were issued.** At 10:18 the local preflight matched the frozen parameter table. All eight workers started in parallel. On the new eighth worker the initial lock check created a root-owned file, blocking the download account. The worker shut down before requesting data. After verifying the failed service, untouched scratch file and absent requests, we corrected the lock ownership and rejoined the same schedule. No other worker restarted.

All eight received the 10:32 start time, but the per-worker parameter table checks failed around 10:31, 10:46 and 11:02. The worker logs distinguish these failures from archive transfers but do not identify an HTTP status or cause. The earlier local success does not establish gateway availability 12 minutes later. These are **not** eight interrupted downloads or a measured concurrency limit.

During the wait we [decoded 1,691 aligned nine-field frames](pilot-checks.md#what-the-five-partial-archives-contain) from three existing prefixes. The terminal inventories reproduced all five nonempty starting inventories exactly. All workers stopped, with protection restored and temporary IPs released, by 11:03:15. Further health checks run locally while compute is off. The archive budget remains one request plus one retry per incomplete pilot within the original time limit.

## Retry interrupted before the expected boundary · 16 December, 07:49 CET (06:49 UTC)

**The 05:55:10 replay of 00220 reached 190,745,564,643 bytes (96.46%) before a `ChunkedEncodingError` at 07:49:53.** It crossed 06:55 and averaged 27.71 MB/s over 6,883 s. The remaining 7.00 GB would have taken ~253 s at that rate. The worker reported the error **311 s before** 07:55:04. The service start time did not change. The repeated `:55` events do not explain all interruptions, and a pace fast enough to finish before the next one is no guarantee of success.

Both overnight replays matched the saved bytes but added **zero new bytes in 372.42 GB**. Cumulative worker traffic reached at least **2.340 TB**, of which at least **1.557 TB (66.5%)** repeated retained offsets. A final worker session rehashed the 197,021,824,764-byte checkpoint successfully at 08:13:49. The gateway ignored Range again at 08:14:11. With too little time left to replay the archive, the worker closed the HTTP 200 response without streaming its body and stopped at 08:15:15. No second parallel worker was admitted.

[What can be read from partial archives](pilot-checks.md#what-the-five-partial-archives-contain) · [731.36 MB staged recovery for 00220](resume.md#smallest-useful-request-to-the-data-owner)

## Overnight gateway checks and replay · 16 December, 05:55 CET (04:55 UTC)

**00220 stopped at 181.68 GB at 05:55:04 CET.** The worker rehashed the 197.02 GB checkpoint before the request. The server ignored the range beginning at 197,013,435,904 and returned HTTP 200 from byte zero at 04:11:41. The stream crossed 04:55, then ended at age 103 min 23 s after matching 181,677,848,458 bytes against the saved prefix. Its average rate was 29.29 MB/s; finishing by 05:55:04 would have required 31.88 MB/s. The time is the worker's response-end log, not a confirmed server-side cutoff.

The same process requested the range again at 05:55:09. Another HTTP 200 replay began at 05:55:10. At 06:06:10 it had compared 17.97 GB at 27.22 MB/s on average. Finishing before 07:55:04 would require 27.51 MB/s from that point, assuming the transfer survives 06:55. No new offsets yet. Cumulative worker traffic reached at least **2.168 TB**, of which at least **1.384 TB (~63.9%)** repeated retained offsets.

Between 19:04 on 15 December and 04:04 on 16 December, **17 of 19** local requests for the small public parameter table returned an HPSS gateway login error. Only 23:13 and 04:04 returned the expected table. These were intermittent checks, not a measurement of continuous downtime. The 23:13 worker failed a deployment check before requesting any archive and stopped after 44 s. The exact failed check was not logged. The next launch added deployment diagnostics and a bounded wait for clock synchronization; its clock was already synchronized when checked.

## Paris retry ended at 99.63% · 15 December, 14:55 CET (13:55 UTC)

**00220 stopped 722,975,492 bytes short.** The retry received 197,021,824,764 of 197,744,800,256 bytes in ~7,199 s. It averaged 27.37 MB/s; finishing by 14:55:04 would have required 27.47 MB/s. At the observed rate, the missing data represents another **26.4 seconds**. The last file write was at **14:55:03.898**. The worker reported a truncated response and exited with status 1 at 14:55:05. These observations locate the failure near the second hourly boundary after the retry, not its cause.

The worker hashed the new partial on disk and stopped at 15:01:58. The earlier 178.32 GB copy remains separate. The retry matched the first 95.42 GB of this trial byte for byte, but we have not independently compared the new file with the older copy or verified a complete archive. No further GETs were queued at 15:20. **[A 731.36 MB source tail](resume.md#smallest-useful-request-to-the-data-owner)** including overlap, with a sender checksum, would now allow an offline join.

The two requests transferred 292.44 GB and added **18.70 GB of new offsets (6.4%)**. Across the pilot, worker traffic reached at least **1.968 TB**, including at least **1.185 TB (60.2%)** of repeated offsets. Count only the longest retained prefix per run, not the sum of overlapping copies. All seven Paris workers are stopped, protected and without public IPs.

## Paris retry survived 13:55:04 CET (12:55:04 UTC)

**The immediate retry of 00220 survived its first hourly boundary.** All 12 samples within 16 s of 13:55:04 showed the same active retry making progress. The file grew from 99.30 GB just before the boundary to 99.38 GB 2.46 s after. This response was ~60 min old, versus ~65 min for the preceding failure. One such pair does not establish a connection age limit or a reliable restart strategy.

By 13:56:37 the retry had matched the entire 95.42 GB from the failed request byte for byte and reached **101.95 of 197.74 GB**. This still adds no offsets beyond the separate 178.32 GB checkpoint. Total worker traffic reached at least **1.873 TB**, including at least **1.108 TB** of repeated offsets (~59.2%). Finishing the network transfer before 14:55:04 would take **27.32 MB/s** from here. The average so far (27.61 MB/s) leaves only ~37 seconds of margin. File verification is separate and can continue offline after receipt.

## Paris immediate retry · 15 December, 12:55 CET (11:55 UTC)

**The same request survived one hourly boundary and failed at the next.** A fresh 00220 GET started at 11:50:22 CET on one Paris worker, writing separately from the retained 178.32 GB prefix. At 11:55:04 it was less than five minutes old and grew from 7.44 to 7.50 GB across the boundary. After ~64 min 42 s, the fetcher reported truncation at **12:55:03.868** (last log write), at **95,415,864,806 of 197,744,800,256 bytes** (48.25%, ~24.6 MB/s). The synchronized worker journal recorded exit 1 at 12:55:03.888, with no service restart. These are client timestamps, not the exact time or cause of a server disconnect.

An observer hashed the separate partial as it grew, confirmed the failure and verified the parameter table before issuing **one retry 0.93 s after the error log**. Despite requesting a range overlapping the cut, it received HTTP 200 from byte zero at 12:55:05. At 13:16:36 the retry had replayed **33.22 GB** at 25.74 MB/s on average. Its log measures incoming bytes; the separate partial stays at 95.42 GB while the recovery code compares those bytes, and the original checkpoint remains untouched. No new coverage yet. No further retries queued.

The two boundaries identified for the retry were 13:55:04 and 14:55:04 (response ages ~60 and ~120 minutes). From 13:16:36, finishing before the latter would require 27.85 MB/s sustained, close to the latest five-minute rate of 27.82 MB/s. Neither survival nor that rate is assured. Pilot traffic has reached at least **1.804 TB**, including at least **1.040 TB (57.6%)** over previously retained offsets. This counts worker archive transfers, not the separate browser experiment.

## Los Angeles trial · 15 December, 10:55 CET (09:55 UTC)

**Moving closer to Berkeley did not improve this download.** One Los Angeles worker requested 00220 from byte zero with the [pilot fetcher](../../e0/fetch.py). No other downloads ran. It received **19.78 of 197.74 GB (10.0%)**, averaging **5.45 MB/s** versus **22.16 MB/s** for the last solo Paris replay of the same archive. The Los Angeles prefix ends well before the 178.32 GB already retained in Paris. It adds no coverage; we did not compare the two files byte for byte.

The worker verified the parameter table before requesting the archive at about 09:54:38 CET. The 118 progress samples advanced monotonically through 19.62 GB at 10:54:41. The serial log then recorded `ValueError` at 19,776,218,812 bytes and exit 1 after disk sync at **10:55:05**. This is the time the script reported failure, not a precise network disconnect timestamp. It is consistent with the earlier `:55` pattern, well before the five-hour client timeout or six-hour VM stop limit. The trial changed provider, client, machine and time as well as region. It does not isolate a cause.

Across the pilot we received at least **1.675 TB** of archive data. At least **911 GB (54.4%)** covered offsets already saved. No further requests were queued at 10:57. For future transfers, prefer extraction near the source or a disk-staged transfer with verified resume support.

## Solo trial outcome · 15 December, 08:55 CET

**00220 failed at 08:55:03.953 CET, not during another system update.** The replacement response started at 07:36:45, survived 07:55 and ended at age 78 min 19 s, within 0.05 s of the [08:55:04 observation time chosen in advance](https://github.com/spolu/tokamak/commit/9ca2e10). It replayed 104.12 of 197.74 GB at 22.16 MB/s, all within the 178.32 GB already saved. Finishing in that interval would have required 42.08 MB/s. This was the only transfer. Neither the Paris network path nor the server side has been isolated as the cause.

The monitoring client lost connectivity and missed the scheduled samples around 08:55. After restoring SSH access, we retrieved the worker's own records: the same service process started at 07:31:29, logged 157 increasing progress samples, then reported a truncated response. The last log write was at 08:55:03.919; the system journal recorded exit status 1 at 08:55:03.953, with no intervening service restart. The partial file's size and modification time did not change. The monitoring gap delayed shutdown by ~48 min (~€0.18 compute and IPv4). We verified all seven workers stopped, protected and without public IPs at 09:43. Storage continues at **€0.3913/h**.

Across the pilot, at least **1,656 GB** of archive data arrived, of which at least **891 GB (53.8%)** repeated already saved bytes. These lower bounds include the 115.54 GB observed before the update and the 104.12 GB replacement response. No further Paris replay is queued.

## Solo trial · 15 December, 06:07–08:00 CET

**The original response did not reach the 07:55 test.** On 00220, the first bytes arrived at 06:07:17. The transfer continued past 06:55:04 at age 47:47 and had replayed 115.54 GB by the 07:27:52 observation (~24 MB/s). At 07:27:58 the worker stopped the download during an automatic Ubuntu update. This was **not** an observed gateway failure.

The unattended upgrade log lists six explicit restarts of the download service; the system journal confirms them between 07:27:58 and 07:31:29. The final process verified the saved prefix and received a new HTTP 200 response from byte zero at 07:36:45. **This different response was only 18:19 old at 07:55:04.** It advanced from 24.43 GB at 07:54:15 to 27.70 GB at 07:56:15. The next observation at 08:55:04 would test a stream age of 78:19 if uninterrupted.

At 08:00:15 the replacement response had replayed 33.95 GB. The saved 178.32 GB prefix had not changed. Including the two observed responses, at least **1,586 GB** have arrived across the pilot, of which at least **821 GB** repeated saved data. These are lower bounds because the service restarts overwrote the first log; the separate monitor retained rounded progress. No other pilot was active. For future launches the worker now claims each attempt once before opening the log, refusing a second invocation even if the operating system explicitly restarts the service. Automatic updates remain enabled.

## Prospective timing check · 15 December, 04:55 CET

**00221 crossed 03:55 but failed at 04:55:03.4 CET**, within a second of the [time chosen in advance](https://github.com/spolu/tokamak/commit/fbae5be5fc13e2d0f79b16401bec17e2def0c453). Interruptions at consecutive hours rule out a single event every two hours as the explanation for all the recent cuts. Other streams crossed the same minute successfully. This is not a documented NERSC timeout.

We sampled the same NTP-synchronized worker 39 s before and 16 and 86 s after 04:55:04. It had passed its previous checkpoint and was appending new bytes. The last file write was at **04:55:03.403**, followed by the truncation log at **04:55:03.757**. At 174.89 of 196.85 GB, it was 21.96 GB short. We verified the old prefix, hashed the extended file and stopped the worker. All seven pilot workers were then stopped, protected and without public IPs.

Across the last two requests that returned archive data (00220 and 00221), only **3.53 of 279.84 GB (1.26%)** were new. Cumulatively, 672.18 of 1,436.55 GB (46.8%) repeated already saved archive bytes. For each run, count the maximum prefix received as saved bytes and the sum of all nonempty response sizes minus that maximum as repeated bytes. This works here because every nonempty response started at byte zero.

### Does the age of the stream matter?

For each observed `:55:04` boundary, measure elapsed time from the first logged response bytes, not worker boot or request initiation. Count a crossing only when the same response continued to advance after the boundary. Multiple rows can reflect the same request at different hours.

| Age at boundary (min:s) | Continued | Stopped near boundary |
|---|---:|---:|
| 22:01–48:12 | 9 | 0 |
| 56:25 | 0 | 1 estimated (00192) |
| 82:01–108:12 | 0 | 5 timestamped |

These ranges summarize the observed samples, not fitted limits. The four off-cycle failures at 16:31 are separate. The sample is small, correlated and selected by successful starts. It suggests an hourly event affecting older transfers, not a proven mechanism or a guaranteed safe window.

**Plan at 05:03:** one 00220 recovery, no concurrent tape downloads, after a fresh metadata check. If data starts at 06:07 CET, the stream would be 48 minutes old at 06:55. Finishing before 07:55:04 requires **30.50 MB/s** over the full response, compared with 31.99 MB/s for the earlier solo 00193 transfer. A 06:12 start would require 31.98 MB/s. This tests whether one pilot can finish, not whether the larger train32 files are practical through this gateway.

## Prospective timing check · 15 December, 03:55 CET

**One of two active transfers failed at 03:55:04 CET.** We chose that time in advance because the previous two incidents occurred at 23:55:04 and 01:55:04. The timing pattern repeated, but the other transfer continued. We do not know the cause.

Both workers reported synchronized clocks. We sampled their transfer services, log timestamps, cumulative response positions and saved file sizes ~40 seconds before, then ~16 and ~86 seconds after 03:55:04 CET. Both requests were still comparing existing bytes, so their partial-file modification times would **not** date this incident.

| Run | First response bytes (CET) | Stream age at 03:55:04 | Observation |
|---|---:|---:|---|
| 00220 | 02:33:03 | 82 min 01 s | Error log updated at 03:55:04.448; service exited at 03:55:04. Truncated at 104.95 of 197.74 GB. Saved prefix unchanged at 178.32 GB. |
| 00221 | 03:11:01 | 44 min 03 s | Same request continued from 66.34 GB at 03:55:02 to 68.07 GB at 03:56:02. Saved prefix unchanged at 171.37 GB. |

At 04:06:32, 00221 had compared 86.22 GB. Across all attempts to that point, **587.03 of 1,347.88 GB (43.6%)** were repeated archive bytes. No additional unique bytes arrived in these two attempts by the checkpoint. The failed worker was stopped and its public IP released.

**Why check 04:55:04 CET?** At that point 00221 would be 104 min 03 s old. The two-hour spacing could also reflect an hourly event affecting only some streams. All four earlier crossings at even hours involved younger streams: 00220 and 00221 at 22:55:04 (42:34 and 48:12 elapsed), 00193 at 00:55:04 (46:03) and 00220 at 02:55:04 (22:01). This small, selected sample establishes neither a duration threshold nor a service policy. Stream ages use the first logged response bytes, not request initiation or time on tape.

## Single-stream interruption · 15 December, 01:55 CET

00193 received HTTP 200 without a Content-Range. From 00:09:01 to 01:55:03 CET the stream averaged **31.99 MB/s**. It matched 129.41 GB of existing data and appended 74.18 GB. The last write was at **01:55:04.480 CET**: 203.58 of 242.36 GB (84.0%). No other pilot was downloading when it stopped. Both attempts to open 00221 during this transfer had returned an HPSS login error, including one after an exact parameter-table match. A healthy metadata probe does not guarantee a healthy archive request.

Through the 01:55 interruption, across the five original nonempty transfers and three full-prefix replays, **1,156.71 GB** of archive data arrived. Of that, **395.86 GB (34.2%)** repeated already saved bytes. This counts archive bytes, not HTTP overhead or error pages. No recovery has returned a usable HTTP 206 yet.

### Timing evidence and transfer risk

The 23:55 and 01:55 interruptions fell in the same second of the hour **two hours apart**, despite different start times, byte counts and numbers of active downloads. The first 00192 failure was also near 15:55 CET on 14 December. Its last logged position was 78.442 GB at 15:54:49. The final 0.375 GB would take ~15 s at the previous 30 s rate; the first inactive sample was at 15:55:26. That time is an **estimate**, not a file timestamp. Four other streams continued through 15:55, then failed together at 16:31. These observations do not establish a periodic outage, its cause or a fixed connection lifetime.

**Sensitivity, not a forecast:** if every request needed to finish within a two-hour window, the maximum file size would be `MB/s × (7,200 − startup seconds) / 1,000` GB. This assumes a start at the beginning of the window and no HTTP resume. Count the frozen [pilot sizes](../../Gkeyll%20TCV%20run%20splits.json) and the [24 additional sizes](../../e0/train32.py) at or below that threshold.

| Per stream | Startup | Capacity | Train8 files that fit | Additional train32 files that fit |
|---|---:|---:|---:|---:|
| 26 MB/s | 0 min | 187.2 GB | 0/8 | 0/24 |
| 32 MB/s | 0 min | 230.4 GB | 4/8 | 0/24 |
| 32 MB/s | 15 min | 201.6 GB | 2/8 | 0/24 |

The smallest additional file is 317.08 GB. It would require **44.04 MB/s** even with zero startup. More workers cannot shorten one file's transfer at a fixed per-stream rate. If the pattern persists, prefer source-side extraction or a transfer staged **on disk** before sending off-site. [NERSC](https://docs.nersc.gov/services/globus/#globus-transfers-and-the-hpss-tape-archive) notes that direct HPSS Globus transfers cannot resume either. One option is for the authors to stage the pilot on CFS and share a [read-only guest collection](https://docs.nersc.gov/filesystems/sharing/#sharing-data-outside-of-nersc). No alternate source assumed.

## Paired interruption · 14 December, 23:55 CET

At 22:01 the gateway returned the correct 7,965-byte parameter table. Two workers received HTTP 200 without a Content-Range. Both compared their entire saved prefixes byte for byte before appending. The third request (00193) returned an HPSS login error. The two active streams then truncated at **23:55:04**, only 0.153 s apart by the workers’ file modification times, despite starting at different times.

| Run | Replayed GB | New GB | Saved GB | Listed GB | Received |
|---|---:|---:|---:|---:|---:|
| 00220 | 131.59 | 46.73 | 178.32 | 197.74 | 90.2% |
| 00221 | 134.86 | 36.50 | 171.37 | 196.85 | 87.1% |

Only **83.23 GB of 349.69 GB** transferred in this attempt were new (23.8%). A range request alone does not establish that the gateway can resume a download. The cause of the synchronized stops is unknown. A fresh metadata check passed at 00:02 on 15 December. One worker began rechecking the 00193 checkpoint before another GET. Keep incomplete inputs separate from verified exports.

## Pilot spend to date

Scaleway estimate from 38 worker leases through 12:27:39 CET on 16 December and elapsed disk time since provisioning, including stopped periods. Account for machine changes at restart. Charge one address per active lease and 430 GB per provisioned worker. These are elapsed-time estimates at the catalog rates below, not a Scaleway invoice. Excludes VAT, separately billed transfers and unrelated infrastructure.

| Resource | Hours | EUR |
|---|---:|---:|
| PRO2-S | 40.346 | 9.013 |
| DEV1-L | 3.878 | 0.166 |
| IPv4 | 44.224 | 0.221 |
| 430 GB disk pairs | 320.302 | 17.905 |
| **Total** | | **27.305** |

Separately, the Los Angeles GCP VM ran for 63 min 28 s. Estimated **US$0.22** at ~$0.161/h for E2 standard (4 vCPU, 16 GiB), $0.005/h for IPv4 and $0.12/GiB-month for 250 GiB of balanced persistent disk (730 h/month). Compute Engine confirmed the VM stopped at 10:57:26 CET and released its ephemeral IP. Assuming the disk remained provisioned and the VM stopped, the GCP estimate is **US$1.27** at 12:27:39 on 16 December. A fresh status check required reauthentication. Retained disks across both providers, including the eighth Paris worker, cost **~€10.73 + US$0.99 per day**. No disk deletion included.

## First correlated interruption · 14 December, 16:31 CET

At 16:31:28–29 CET the four remaining streams all ended within 0.73 s of one another (partial-file modification times). All four reported curl error 18, despite different start times, byte counts and healthy progress beforehand. At 16:57 a request for the public 7,965-byte parameter table returned HTTP 200 with a 290-byte HPSS login error. This suggests a shared failure; the cause is unconfirmed. Neither a fixed byte limit nor a fixed connection timeout follows from these observations.

| Train8 run | Saved GB | Listed GB | Received |
|---|---:|---:|---:|
| 00192 (earlier interruption) | 78.82 | 234.58 | 33.6% |
| 00193 | 129.41 | 242.36 | 53.4% |
| 00194 | 128.76 | 246.90 | 52.1% |
| 00220 | 131.59 | 197.74 | 66.5% |
| 00221 | 134.86 | 196.85 | 68.5% |

**603.44 GB saved after the first interruption.** Three other runs had no payload. Workers were parked after hashing the partial files. Compare the small table against its frozen bytes before requesting another archive. Only an exact 206 Content-Range plus matching overlap establishes resumption; a 200 response requires replaying and comparing the entire existing prefix. [Recovery checks](../../e0/recover.py)

Do not extrapolate a completion date from the earlier concurrent rates.

## Current increment: 24 more training runs, no validation

The [train32 increment](../../e0/train32.py) totals 8,294,928,863,744 bytes. For four successful concurrent downloads at 24–26 MB/s each, assume 15 min startup and 60 min postprocessing per mean archive (345.6 GB). With eight PRO2-S the [estimator](../../e0/estimate.py) gives **24.6–26.4 h / €56–60** after the pilot. With six it gives **25.6–27.4 h / €45–48**. Includes queueing, provisioned scratch and a nominal 1 TB output disk, excludes VAT and post-run retention. These are uninterrupted scenarios, not deadlines. A full replay after failure can add hours. Substitute measured pilot processing and output sizes before launch.

## E1–E3: would eight more workers help?

**Not at the observed concurrency.** Four streams averaged **114.5 MB/s** over 1,092 s. Earlier, five averaged **128.0 MB/s** over 2,375 s. The fifth stream coincided with only ~12% more throughput; these are different intervals, not a controlled scaling test. A sixth request returned a login error. Run 00192 stopped after 78.82 GB; the gateway returned HTML on recovery. We preserved the partial file. No successful range response yet.

Budget **22.273 TB after train8**: dispatch the shared 16 validation runs, 24 additional train32 runs, then 32 more for train64. Longest first within each group. Start the next group when a slot opens. The times below include processing and queueing but not pilot time, a second bulk transfer, or scientific review.

| PRO2-S | Streams × MB/s | Validation ready | E1–E2 ready | E3 ready | Idle worker-hours | EUR ex VAT |
|---:|---|---:|---:|---:|---:|---:|
| 8 | 4 × 28.5 | 13.0 h | 35.0 h | 59.5 h | 165 | 141 |
| 16 | 4 × 28.5 | 13.0 h | 35.0 h | 59.5 h | 589 | 264 |
| 8 | 5 × 24 | 14.5 h | 34.5 h | 58.4 h | 105 | 136 |
| 16 | 5 × 24 | 13.6 h | 33.5 h | 57.8 h | 500 | 252 |
| 8 | 8 × 24 | 9.1 h | 24.8 h | 42.9 h | 0 | 103 |
| 16 | 12 × 24 | 6.4 h | 15.7 h | 25.8 h | 48 | 115 |
| 16 | 16 × 24 | 5.8 h | 14.1 h | 22.5 h | 0 | 101 |

Only four and five simultaneous streams have been observed. Model 15 min startup and 55 min postprocessing per mean archive, scaled by bytes for postprocessing. These are assumptions. Queueing workers remain billable in the model; parking them saves compute, not disk charges. No allowance for replaying partial archives. The one-day target for these 72 runs needs **258 MB/s** sustained before overhead. The proposed 8 + 8 split (Paris 2 + Paris 1) requires actual stock and productive transfers, not just quota.

```sh
uv run --locked python -m e0.estimate --machine PRO2-S --workers 8 --slots 5 \
  --mb-s 24 --wait-min 15 --process-min 55 --remaining --validation-first LOG1 LOG2 LOG3 LOG4 LOG5
```

Use `--hypothetical` to model 16 workers. The estimator never starts a machine. Private transfer logs supply the measured overlap; `--mb-s` overrides per-stream speed for the projection.

## Measurements

- First request → first 4 MiB: **351, 758, 739, 802, 775 seconds** for 00192, 00193, 00194, 00220, 00221. Includes zero-byte failures, manual backoff and retries. Some requests closed after ~600 s without delivering any bytes. Other attempts received a short HTML login error, not an archive. Two pilots with no payload were parked. These waits describe successful starts only.
- **124.7 MB/s combined** from 14:15:14 through 14:20:35 UTC (321 s). Interpolate the byte counters to the common interval. Rates in the same order: 23.68, 26.37, 24.17, 26.35, 24.14 MB/s. One DEV1-L (00194), four PRO2-S. Five concurrent streams worked; this does not establish an HPSS limit, long-run rate, or scaling to seven DEV1-L machines.
- Longer overlap: five streams from 14:15:14–14:54:49 UTC (22.99, 25.44, 26.53, 25.83, 27.25 MB/s); four excluding 00192 from 14:56:20–15:14:32 UTC (29.46, 30.10, 24.60, 30.35 MB/s). These are bytes transferred, not verified usable bytes.
- One cold sequential SHA-256 trial per type, 4 GiB each while downloading. Measured disk reads equal the test size: **210 MB/s DEV1-L, 530 MB/s PRO2-S**. At the remaining mean archive size (306.2 GB), two full hash passes alone would take ~49 and ~19 min respectively. The fetcher checks the on-disk copy against the incoming digest; the offline extractor independently verifies the captured archive.
- Prefix probe: eight complete electron snapshots per run. Median read/decode/reduce after the first snapshot: **1.54 s DEV1-L, 1.19 s PRO2-S**. Files can be cached. 509,608,382 bytes → 5,308,416 bytes of cell means per sampled snapshot. Only the complete archive can establish frame counts, channel coverage, reduction accuracy and final bytes.

## Historical comparison: could the full 232-run remainder finish in 24 hours?

**Not with the measured source throughput.** For the 232 runs after the pilot, 71.028 TB / 86,400 s = **822 MB/s** sustained, 6.6× the five-stream observation. At 124.7 MB/s, transfers alone take 158 h. Even just the remaining E1–E3 cohort would take 49.6 h before startup and local work.

At 24 MB/s plus 15 min startup per run, tape requests would occupy ~880 slot-hours: at least **37 simultaneous transfers** on average over the day, ignoring queueing and the last extraction. The table applies the same per-archive scheduler and assumes 55 min mean postprocessing on PRO2-S. All scenarios here are **hypothetical**, not capacity reservations or changes to pilot admission.

| Source | PRO2-S | Transfer slots | Per stream | Hours | EUR | Worker + output disks |
|---|---:|---:|---:|---:|---:|---:|
| Five-stream scenario | 8 | 5 | 24 MB/s | 179.1 | 426 | 4.44 TB |
| Unrealistic portal extrapolation | 48 | 48 | 24 MB/s | 23.7 | 316 | 21.64 TB |
| Pre-staged, no tape wait | 20 | 10 | 120 MB/s | 20.0 | 113 | 9.60 TB |

The staged scenario needs **1.2 GB/s** peak aggregate delivery. At 75 min processing instead of 55, it takes 24.04 h / €136. Staging, transfers billed separately, setup, floor statistics and scientific review are **outside** this clock. Disk figures exclude unrelated volumes and retaining a second raw copy. Reproduce the third row with `--hypothetical --machine PRO2-S --workers 20 --slots 10 --mb-s 120 --wait-min 0 --process-min 55 --remaining` and the same logs.

- At 16:15 CET PRO2-S was available in fr-par-2 and out of stock in fr-par-1. The account's displayed PRO2-S quota exceeds the [published default](https://www.scaleway.com/en/docs/organizations-and-projects/organization/organization-quotas). This does not reserve stock or confirm block-storage quota. Check [both limits](https://console.scaleway.com/organization/quotas) before provisioning. Sixteen workers plus the modeled output disk require 7.88 TB, excluding unrelated volumes.
- [NERSC](https://docs.nersc.gov/services/science-gateways/) explicitly describes the public tape portal as low-performance, for infrequent access, with two connections per IP. Do not try to force a bulk transfer through it. Ask the dataset owners about a [staged CFS / Globus guest collection](https://docs.nersc.gov/services/globus/) or running the reduction near the data. A staged source and quota confirmation are prerequisites to quoting a one-day turnaround.

## Historical full-scan machine comparison, outside the current scope

71.028 TB = 216 more training + 16 validation runs. Sort the listed sizes largest first. One archive per worker; occupy a tape slot while staging and transferring. Release the slot during disk checks and extraction. Model **at most five simultaneous requests**, not eight. Estimate queue time as billable. Assume 24 MB/s per transfer, 15 min startup including retries, then **assume** 100 min DEV1-L / 55 min PRO2-S for the mean run, scaled by bytes. This includes both disk checks, indexing, reduction, reconstruction and output verification. Full timings are pending.

| Workers | Tape slots | Days | EUR ex VAT |
|---|---:|---:|---:|
| 2 DEV1-L | 2 | 26.5 | 214 |
| 4 DEV1-L | 4 | 13.2 | 173 |
| 5 DEV1-L | 5 | 10.7 | 166 |
| 6 DEV1-L | 5 | 8.9 | 160 |
| **7 DEV1-L** | **5** | **7.7** | **158** |
| 8 DEV1-L | 5 | 7.5 | 171 |
| 5 PRO2-S | 5 | 9.2 | 340 |
| 7 PRO2-S | 5 | 7.5 | 377 |

This comparison predates the PRO2-S decision. With five transfer slots, the eighth worker mostly waits. Sensitivity for seven DEV1-L: **7.1 days / €146** at 25 MB/s, 12 min startup, 80 min processing; **9.2 days / €189** at 21 MB/s, 30 min startup, 120 min processing. These are scenarios, not confidence limits. Sustained service outages or a broken large download could exceed them. E1–E3 only (72 more runs including validation, 22.27 TB) would take ~61 hours / €51 at the central settings. These subsets overlap; do not sum them.

Reproduce the central scenario with five simultaneous successful transfer logs (keep these private):

```sh
uv run --locked python -m e0.estimate --machine DEV1-L --workers 7 --slots 5 \
  --mb-s 24 --wait-min 15 --process-min 100 --remaining LOG1 LOG2 LOG3 LOG4 LOG5
```

Scaleway Paris 2 catalog, EUR per hour: DEV1-L 0.04284, PRO2-S 0.22338, IPv4 0.005, 5K block 0.000130/GB. Stop compute and release IP at worker completion. Budget 430 GB per worker plus a shared 1 TB volume for the campaign. No extra storage server assumed. Including the output volume makes shorter schedules cheaper until workers queue. Ongoing retention, separately billed transfers, a private cold copy of all originals, future model work and pilot spend are **not** in the table. Keeping 1 TB on 5K block after the campaign costs €94.90 per 730 h. A stopped worker's two volumes still cost €0.0559/h. The raw archives remain available separately at NERSC; do not assume a second 72.8 TB copy on Scaleway is free.

Replace assumptions with eight-run timings, storage measurements, throughput under retries and a retention decision before scaling. The original €7–9 pilot estimate predates the interrupted archive and machine changes; it is not a cap or a bill. No full export or reference result claimed.
