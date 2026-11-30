# Dogs vs. Cats Classification: Vanilla CNN vs. Fine-Tuned VGG16

CSCN8010 | Practical Lab 3 | Sukhchain Singh

## Overview

A custom CNN trained from scratch is compared with ImageNet-pretrained VGG16, using frozen feature extraction followed by selective Block 5 fine-tuning.

## Dataset and methodology

The [Kaggle Dogs vs. Cats dataset](https://www.kaggle.com/datasets/biaiscience/dogs-vs-cats) is reduced to the prescribed 5,000 images. Per class, indices 0-999 are used for training, 1000-1499 for validation, and 1500-2499 for testing. Images are resized to 180 * 180 RGB. Augmentation is applied only during training. CNN inputs are rescaled; VGG16 inputs use ImageNet preprocessing. Checkpoints are selected by minimum validation loss.

## Held-out test results

| Metric | Vanilla CNN | Fine-tuned VGG16 |
| --- | ---: | ---: |
| Accuracy | 64.60% | 97.80% |
| Precision (dog) | 61.89% | 98.28% |
| Recall (dog) | 76.00% | 97.30% |
| F1 (dog) | 68.22% | 97.79% |
| Average precision | 73.48% | 99.85% |
| Incorrect predictions | 708 | 44 |
| Parameters | 109,889 | 14,846,273 |
| Training time (minutes) | 2.28 | 10.07 |

VGG16 improved test accuracy by 33.2 percentage points. The custom CNN remains a smaller and faster-to-train baseline. Timing is environment-specific. Ambiguous multi-animal images, occlusion, lighting and limited training data are limitations; external generalization was not tested.

## Reproduce

Use Google Colab with a GPU, or install dependencies with `pip install -r requirements.txt` in a compatible Python environment. Open [the executed notebook](Practical_Lab_3_Dogs_vs_Cats.ipynb) and run cells in order. Internet access is required for Kaggle data and ImageNet weights. Results can vary across hardware and software versions. The notebook creates the data subsets and model checkpoints, which are excluded from version control.

## References

- [Course dataset notebook](https://github.com/CSCN8010/CSCN8010/blob/main/dl_class_notebooks/05A_asirra_the_dogs_vs_cats_dataset.ipynb)
- [Course VGG16 notebook](https://github.com/CSCN8010/CSCN8010/blob/main/dl_class_notebooks/05D_fine_tuning_vgg16.ipynb)
- [VGG paper](https://arxiv.org/abs/1409.1556)
- [Keras transfer learning guide](https://keras.io/guides/transfer_learning/)
