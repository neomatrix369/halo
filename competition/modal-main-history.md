# Halo Modal cutover and run history

## Environment cutover on December 9, 2026 UTC

Halo runs started using `neomatrix369/white-circle-halo-hackathon` on December 9. The December 8 and early December 9 runs below keep their original app IDs, logs, usage and artifact paths in `neomatrix369/main`.

| Resource | Original `main` object | New `white-circle-halo-hackathon` object |
| --- | --- | --- |
| `halo-runs` Volume v2 at `/mnt/halo` | `vo-AjWUE9tWusUg0ypkwFfHbY` | `vo-kZyL0n5FdmfSTtp7Wamkzl` |
| `huggingface-secret` | `st-ufFq9D4tn7v5hwQhZViC9m` | `st-kqru0nSX19OA7i0UAZc2nJ` |
| `halo-env` | `st-fAxEwCEnguymrUE6hzGWp4` | `st-ibmT7yNZq0v8ZMV0jOqbmV` |

The copy mounted the original Volume read-only and preserved relative paths. A new container compared the committed copy with the original and found zero mismatches across 953 entries, including SHA-256 checks for all 744 files (44,690,940,642 bytes). The authentication check verified access to the pinned private Hugging Face dataset and authenticated to W&B in the new environment.

[New Modal environment](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon) · [Volume copy](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-wwoIdWnnOi60xMq3lzuV0p) · [Read-back verification](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-mnxuKQAev2z0OemrWO5Z3D) · [Secret verification](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-BDMsECMd4Vshtm5owzAT5J) · [Smoke runs in the ledger](../agent-docs/PROGRESS.md#modal-environment-cutover-on-2026-12-09)

## Inspect an earlier run

With Modal authenticated to the `neomatrix369` workspace, use `--env` with the previous environment name for the original logs and artifact paths. Replace `APP_ID` with an ID from the inventory.

```bash
HALO_PREVIOUS_MODAL_ENVIRONMENT=main
APP_ID=ap-udxoQ6bvPV7teGpgYqqI4M
modal app logs --env "$HALO_PREVIOUS_MODAL_ENVIRONMENT" "$APP_ID"
modal volume ls --env "$HALO_PREVIOUS_MODAL_ENVIRONMENT" halo-runs /evaluations
```

For new jobs, use the [current environment commands](../human-docs/modal.md#halo-competition-environment).

## Inventory from the original environment

As of December 9, 2026 at 03:03 UTC, Modal showed 27 apps with Halo names, all stopped. No containers were running in `main`. [Modal main environment](https://modal.com/apps/neomatrix369/main)

The December 7–9 UTC window contains 13 verified Halo apps on December 8 and 14 on December 9. December 7 had no Halo apps in the available data. Modal’s general app list includes only running, deployed, and recently stopped apps. The historical list also uses billed usage, which can omit older runs that generated no billed usage.

## Halo apps

| Created (UTC) | Stopped (UTC) | Modal app | App ID and dashboard |
| --- | --- | --- | --- |
| 2026-12-08 16:59:56Z | 2026-12-08 17:05:38Z | `halo-hopper-smoke` | [`ap-x4CsCBd9qKFc8c5xz71Vrn`](https://modal.com/apps/neomatrix369/main/ap-x4CsCBd9qKFc8c5xz71Vrn) |
| 2026-12-08 17:05:47Z | 2026-12-08 17:06:13Z | `halo-hopper-smoke` | [`ap-HHClqHUPQHRfo3KuvEQRxg`](https://modal.com/apps/neomatrix369/main/ap-HHClqHUPQHRfo3KuvEQRxg) |
| 2026-12-08 17:17:43Z | 2026-12-08 17:18:04Z | `halo-hopper-smoke` | [`ap-598Of52mzLYSarorPnCYSI`](https://modal.com/apps/neomatrix369/main/ap-598Of52mzLYSarorPnCYSI) |
| 2026-12-08 22:50:10Z | 2026-12-08 22:51:34Z | `halo-runtime-probe` | [`ap-H1Tm5jBpCUZPraXagpVCao`](https://modal.com/apps/neomatrix369/main/ap-H1Tm5jBpCUZPraXagpVCao) |
| 2026-12-08 22:51:47Z | 2026-12-08 22:52:30Z | `halo-runtime-probe-gpu` | [`ap-5qDi9AZYqMkq3TtLRupQPc`](https://modal.com/apps/neomatrix369/main/ap-5qDi9AZYqMkq3TtLRupQPc) |
| 2026-12-08 23:05:02Z | 2026-12-08 23:05:34Z | `halo-hopper-smoke` | [`ap-MbXIVScj6ov06IrVrwpAIG`](https://modal.com/apps/neomatrix369/main/ap-MbXIVScj6ov06IrVrwpAIG) |
| 2026-12-08 23:08:00Z | 2026-12-08 23:08:23Z | `halo-hopper-smoke` | [`ap-EFeLXBBzoOWx1xl2TAVCSz`](https://modal.com/apps/neomatrix369/main/ap-EFeLXBBzoOWx1xl2TAVCSz) |
| 2026-12-08 23:13:12Z | 2026-12-08 23:13:22Z | `halo-auth-check` | [`ap-VTYYe9LpIG7GHpPApfMyOO`](https://modal.com/apps/neomatrix369/main/ap-VTYYe9LpIG7GHpPApfMyOO) |
| 2026-12-08 23:19:40Z | 2026-12-08 23:19:50Z | `halo-auth-check` | [`ap-irmZAnvs0wVEGbzJKDSkj0`](https://modal.com/apps/neomatrix369/main/ap-irmZAnvs0wVEGbzJKDSkj0) |
| 2026-12-08 23:22:48Z | 2026-12-08 23:23:47Z | `halo-sft-checkpoint-smoke` | [`ap-nJZVN1p0uRQxO1WJVSH6cJ`](https://modal.com/apps/neomatrix369/main/ap-nJZVN1p0uRQxO1WJVSH6cJ) |
| 2026-12-08 23:23:47Z | 2026-12-08 23:24:51Z | `halo-sft-checkpoint-smoke` | [`ap-VwVHAZZMnRd24uTV8mCBuA`](https://modal.com/apps/neomatrix369/main/ap-VwVHAZZMnRd24uTV8mCBuA) |
| 2026-12-08 23:24:58Z | 2026-12-08 23:27:35Z | `halo-sft-checkpoint-smoke` | [`ap-Gb2iLQdxiBSb2RkcvS9BPW`](https://modal.com/apps/neomatrix369/main/ap-Gb2iLQdxiBSb2RkcvS9BPW) |
| 2026-12-08 23:27:41Z | 2026-12-08 23:31:43Z | `halo-sft-checkpoint-smoke` | [`ap-yRuZW2rjefzw1yTiRpm1Dh`](https://modal.com/apps/neomatrix369/main/ap-yRuZW2rjefzw1yTiRpm1Dh) |
| 2026-12-09 00:00:30Z | 2026-12-09 00:02:52Z | `halo-sft-checkpoint-smoke` | [`ap-gApYNP0QbXFg305aunOYnF`](https://modal.com/apps/neomatrix369/main/ap-gApYNP0QbXFg305aunOYnF) |
| 2026-12-09 00:03:32Z | 2026-12-09 00:05:27Z | `halo-sft-checkpoint-smoke` | [`ap-shiLWBE8Ukm9CQJnrxshBW`](https://modal.com/apps/neomatrix369/main/ap-shiLWBE8Ukm9CQJnrxshBW) |
| 2026-12-09 00:33:45Z | 2026-12-09 00:39:59Z | `halo-output-baseline` | [`ap-AI0JAAxaRzzak8rDA1NUkJ`](https://modal.com/apps/neomatrix369/main/ap-AI0JAAxaRzzak8rDA1NUkJ) |
| 2026-12-09 00:39:53Z | 2026-12-09 00:41:34Z | `halo-output-pilot` | [`ap-jxzeZ945kqXEvGjVkPzfh7`](https://modal.com/apps/neomatrix369/main/ap-jxzeZ945kqXEvGjVkPzfh7) |
| 2026-12-09 00:41:45Z | 2026-12-09 00:44:15Z | `halo-output-pilot` | [`ap-udxoQ6bvPV7teGpgYqqI4M`](https://modal.com/apps/neomatrix369/main/ap-udxoQ6bvPV7teGpgYqqI4M) |
| 2026-12-09 00:44:18Z | 2026-12-09 00:46:12Z | `halo-output-pilot` | [`ap-icEFLsVguZ4wmvLuZULF3j`](https://modal.com/apps/neomatrix369/main/ap-icEFLsVguZ4wmvLuZULF3j) |
| 2026-12-09 01:27:27Z | 2026-12-09 01:28:01Z | `halo-wandb-cpu-check` | [`ap-OSwTtbYPsXM22bbOlnJYsU`](https://modal.com/apps/neomatrix369/main/ap-OSwTtbYPsXM22bbOlnJYsU) |
| 2026-12-09 01:28:50Z | 2026-12-09 01:29:22Z | `halo-wandb-cpu-check` | [`ap-fVCAEerKlVLVDFQ66oau5K`](https://modal.com/apps/neomatrix369/main/ap-fVCAEerKlVLVDFQ66oau5K) |
| 2026-12-09 01:52:19Z | 2026-12-09 01:53:07Z | `halo-output-pilot` | [`ap-VEkSY4gqo3PPP8dIl34ZFL`](https://modal.com/apps/neomatrix369/main/ap-VEkSY4gqo3PPP8dIl34ZFL) |
| 2026-12-09 01:53:57Z | 2026-12-09 01:56:16Z | `halo-output-pilot` | [`ap-PoxRFxiRMNVRnVSKu3N1vZ`](https://modal.com/apps/neomatrix369/main/ap-PoxRFxiRMNVRnVSKu3N1vZ) |
| 2026-12-09 01:57:13Z | 2026-12-09 02:00:51Z | `halo-output-pilot` | [`ap-rv50tMfea0QITsIdQuDpb1`](https://modal.com/apps/neomatrix369/main/ap-rv50tMfea0QITsIdQuDpb1) |
| 2026-12-09 02:47:43Z | 2026-12-09 02:49:07Z | `halo-output-pilot` | [`ap-89ooB0Zb4HDtDcwQHidFgS`](https://modal.com/apps/neomatrix369/main/ap-89ooB0Zb4HDtDcwQHidFgS) |
| 2026-12-09 02:47:43Z | 2026-12-09 02:50:52Z | `halo-output-pilot` | [`ap-srUeV9YhTAsmPF5welkmK8`](https://modal.com/apps/neomatrix369/main/ap-srUeV9YhTAsmPF5welkmK8) |
| 2026-12-09 02:51:14Z | 2026-12-09 02:53:05Z | `halo-output-pilot` | [`ap-rAk34wCviTTLIIKytZOjGU`](https://modal.com/apps/neomatrix369/main/ap-rAk34wCviTTLIIKytZOjGU) |

## Shell sessions with unverified project attribution

Modal also recorded five stopped apps named `modal shell` on December 8. Their metadata did not establish whether they belong to Halo.

| Created (UTC) | Stopped (UTC) | Modal app | App ID and dashboard |
| --- | --- | --- | --- |
| 2026-12-08 17:22:48Z | 2026-12-08 17:23:06Z | `modal shell` | [`ap-CmwQwWgaXyzU2qK9q4YARy`](https://modal.com/apps/neomatrix369/main/ap-CmwQwWgaXyzU2qK9q4YARy) |
| 2026-12-08 22:44:31Z | 2026-12-08 22:44:44Z | `modal shell` | [`ap-HgijL9ylqDfY2fcAdwVUsD`](https://modal.com/apps/neomatrix369/main/ap-HgijL9ylqDfY2fcAdwVUsD) |
| 2026-12-08 22:46:08Z | 2026-12-08 22:48:02Z | `modal shell` | [`ap-Lx1KaTCW6lsQJ5LN5ZsfUG`](https://modal.com/apps/neomatrix369/main/ap-Lx1KaTCW6lsQJ5LN5ZsfUG) |
| 2026-12-08 23:29:14Z | 2026-12-08 23:29:19Z | `modal shell` | [`ap-WF4kT41xDhSLrTuO3ZIUUC`](https://modal.com/apps/neomatrix369/main/ap-WF4kT41xDhSLrTuO3ZIUUC) |
| 2026-12-08 23:30:20Z | 2026-12-08 23:30:26Z | `modal shell` | [`ap-iRv7EfZBvHq9v0FRMY2PiM`](https://modal.com/apps/neomatrix369/main/ap-iRv7EfZBvHq9v0FRMY2PiM) |

Sources were `modal app list -e main --json`, `modal billing report --start 2026-12-07 --end 2026-12-10 --resolution h --json`, Modal’s app metadata by app ID, and `modal container list -e main --json`.
