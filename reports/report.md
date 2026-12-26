# Train, infer, fine-tune, infer again

_Generated 2026-12-26 by `report.py`. Baseline run: `base`._

A small CNN was trained from scratch on clean Fashion-MNIST, then tested on clean images and on a **shifted** domain (each image rotated 10–30° with sensor noise σ=0.05). It was then fine-tuned on 4,000 shifted images it had never seen, and tested again.

## Headline numbers

| Model | Trainable params | Clean accuracy | Shifted accuracy | Shifted macro-F1 | Shifted ECE | Images/s |
|---|---:|---:|---:|---:|---:|---:|
| Base (trained on clean) | 288,170 | 93.3% | 48.1% | 0.469 | 0.201 | 42,547 |
| Fine-tuned, head only | 1,290 | 88.8% | 74.2% | 0.741 | 0.045 | 42,402 |
| Fine-tuned, full | 288,170 | 90.1% | 84.1% | 0.841 | 0.040 | 42,478 |

![Accuracy by model and test set](accuracy_comparison.png)

## What fine-tuning changed

- **Fine-tuned, head only**: shifted accuracy 48.1% → 74.2% (+26.2 pts); clean accuracy 93.3% → 88.8% (-4.5 pts). On shifted images it fixed 3,023 the baseline got wrong and broke 407 it got right.
- **Fine-tuned, full**: shifted accuracy 48.1% → 84.1% (+36.1 pts); clean accuracy 93.3% → 90.1% (-3.2 pts). On shifted images it fixed 3,861 the baseline got wrong and broke 251 it got right.
- **Speed is unchanged** (42,402–42,547 images/s; single image ≈0.34 ms on mps). Fine-tuning changes the weights, not the architecture, so inference costs the same.

### Image by image (test sets, compared with the baseline)

| Model | Test set | Fixed | Broken | Net | Still right | Still wrong |
|---|---|---:|---:|---:|---:|---:|
| Fine-tuned, head only | Clean test images | 127 | 580 | -453 | 8,750 | 543 |
| Fine-tuned, head only | Shifted test images | 3,023 | 407 | +2,616 | 4,398 | 2,172 |
| Fine-tuned, full | Clean test images | 157 | 478 | -321 | 8,852 | 513 |
| Fine-tuned, full | Shifted test images | 3,861 | 251 | +3,610 | 4,554 | 1,334 |

### Confidence and calibration on shifted images

A well-calibrated model's confidence matches its accuracy. A large gap means it is sure of itself while wrong.

| Model | Accuracy | Mean confidence | Gap | Confidence when right | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| Base (trained on clean) | 48.1% | 68.1% | +20.1 pts | 78.3% | 58.8% |
| Fine-tuned, head only | 74.2% | 69.9% | -4.3 pts | 76.6% | 50.7% |
| Fine-tuned, full | 84.1% | 88.1% | +4.0 pts | 92.0% | 67.8% |

## Fine-tuning progress

![Fine-tuning curves](finetune_curves.png)

| Model | Epoch | Shifted val accuracy | Clean val accuracy |
|---|---:|---:|---:|
| Fine-tuned, head only | 0 | 52.2% | 93.0% |
| Fine-tuned, head only | 5 | 74.2% | 88.7% |
| Fine-tuned, head only | 10 | 76.9% | 89.1% |
| Fine-tuned, full | 0 | 52.2% | 93.0% |
| Fine-tuned, full | 5 | 85.8% | 90.5% |
| Fine-tuned, full | 10 | 86.1% | 89.8% |

## Per-class recall on shifted images

Recall = of all images of this class, the share the model labelled correctly.

| Class | Base (trained on clean) | Fine-tuned, head only | Fine-tuned, full | Change (Fine-tuned, full) |
|---|---:|---:|---:|---:|
| T-shirt/top | 37.9% | 67.9% | 78.1% | +40.2 pts |
| Trouser | 30.7% | 89.6% | 95.3% | +64.6 pts |
| Pullover | 12.1% | 62.2% | 78.1% | +66.0 pts |
| Dress | 41.8% | 73.7% | 86.6% | +44.8 pts |
| Coat | 46.0% | 57.2% | 71.5% | +25.5 pts |
| Sandal | 74.1% | 89.8% | 94.8% | +20.7 pts |
| Shirt | 33.0% | 41.6% | 53.9% | +20.9 pts |
| Sneaker | 64.3% | 88.9% | 94.0% | +29.7 pts |
| Bag | 76.8% | 87.3% | 94.8% | +18.0 pts |
| Ankle boot | 63.8% | 83.9% | 94.4% | +30.6 pts |

## Most common mistakes on shifted images

- **Base (trained on clean)**: T-shirt/top → Dress (308), Sneaker → Bag (266), Trouser → Ankle boot (243)
- **Fine-tuned, head only**: Coat → Pullover (175), Shirt → Pullover (157), Shirt → T-shirt/top (154)
- **Fine-tuned, full**: Shirt → T-shirt/top (162), Shirt → Coat (131), Coat → Pullover (121)

## Examples

![Example predictions](examples.png)

## Base model training

![Base training curves](base_training.png)

## What the metrics mean

- **Accuracy**: share of images classified correctly.
- **Macro-F1**: F1 (balance of precision and recall) averaged over the 10 classes equally; it drops if the model ignores some classes.
- **ECE** (expected calibration error): average gap between confidence and accuracy, 0 is perfect.
- **Fixed / broken**: images whose prediction went from wrong to right / right to wrong compared with the baseline. Accuracy hides that both happen at once.
- **Images/s**: batched inference throughput (batch 256) on this machine.
