# Research log

Key findings and decisions, newest first. Details live in the linked files and docs.

## 2026-12-15

### Decisions
- **Target is US signs (MUTCD).** GTSRB (German) is only for checking the pipeline.
- **Synthetic data is worth trying.** The plan is to paste sign templates into real road photos and train on that alongside real photos, never instead of them.
  Proposal: [Synthetic US traffic sign data](https://claude.ai/artifact/1cTMNjzMnPN7eRk9pFm1bs).

### Pilot run: GTSRB, 8 epochs (`runs/pilot`)
| | |
|---|---|
| Purpose | Check the training pipeline end to end |
| Data | GTSRB, 43 classes: 33,359 train / 5,850 val / 12,630 official test |
| Val split | Whole tracks (physical signs) held out, so no near-duplicate leakage |
| Setup | `TrafficSignCNN` (332K params), 48 px, batch 128, defaults otherwise |
| Time | ~2.6 min total, ~16 s/epoch (Mac GPU, MPS) |
| **Test accuracy** | **97.4%** |
| Val accuracy | 98.4% (still rising slightly at epoch 8) |

Weakest test classes: double curve 48%, 20 km/h 60%, ice/snow 86%, bumpy road 89%, 60 km/h 90%.
Four of the five have fewer training images than the median class (510). 60 km/h has 1,200 images, so it's probably being confused with the other speed limits.

**Takeaway:** the pipeline works. The errors that remain are in rare classes, which is where synthetic data should help most.

Reproduce: `python prepare_gtsrb.py data/raw data/gtsrb && python train.py --data data/gtsrb --epochs 8 --out runs/pilot`
