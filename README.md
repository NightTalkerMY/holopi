# HoloPi Reproducibility

This repository brings together the three component experiments from the HoloPi manuscript. Each directory contains its own setup instructions, frozen configuration and retained results for comparison.

| Experiment | How to obtain its inputs |
| --- | --- |
| [LARA retrieval and batching](lara/README.md) | Download the exact MS MARCO and Bitext source files using the links and checksums in the LARA instructions. |
| [DART gesture segmentation](dart/README.md) | Restore the landmark streams, frame timing and manual boundary annotations from the existing restricted DART archive. Replay uses these inputs. The original participant videos remain private. |
| [CATT-ASD active speaker detection](catt-asd/README.md) | Restore the AVA and Columbia caches from the study's Hugging Face dataset. Restore saved checkpoints from the archived MSSG checkout to evaluate the exact trained models. |

## Source snapshots

- `lara/` and `dart/` code and frozen results come from `CNEE_full_submission` commit `107980727aa3f057e08734387aca57e17767faa1`. Their READMEs were updated for this checkout.
- `catt-asd/` comes from the study's MSSG fork at `2210ecc198d979e99d9f2bd33885867aef53a89e`. The [upstream README](catt-asd/MSSG_UPSTREAM.md) and [license](catt-asd/LICENSE) preserve its attribution.
