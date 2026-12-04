# ML helpers

## ResNet20 trained from scratch

`models.CustomResNet20(num_classes=10, in_channels=1)` implements the CIFAR
ResNet20 structure: a 3x3 stem, three stages of three two-convolution residual
blocks (16/32/64 channels), adaptive average pooling, and a linear classifier.
It has 269,434 trainable parameters for one input channel and ten classes.
There are no pretrained weights, frozen parameters, or frozen BatchNorm
statistics. The output is logits for CrossEntropyLoss, not softmax probabilities.

At stage transitions, option-A shortcuts subsample by stride 2 and zero-pad
channels without learned projections. Otherwise they are identities. Comments
in `models.py` explain each step. No initial max-pool is used: 224x224 maps
remain 224x224, 112x112, then 56x56 through the stages. Small parameter count
therefore does not guarantee low activation memory or low runtime at 224x224.

In `notebooks/valid_v2v3v4_ResNet.ipynb`, set the following CONFIG entries:

```python
"version": "v4",
"model": "CustomResNet20",
"Kmin": 1024,
"scale": None,
"checkpoint_name": None,
```

The full-width checkpoint setting is ignored for this model. Model construction
is seeded before random initialization. New checkpoints store `architecture`,
and the GD inference notebook can reconstruct ResNet20 from it. Existing
notebook configuration defaults are unchanged. Use a fresh kernel and run from
the top. Configure the optimizer, scheduler, and epoch budget for scratch
training rather than assuming a short fine-tuning schedule will suffice.
For standalone inference, use `data_root_override="output/v4_Kmin1024"` to
select the current feature directory, and choose the matching test manifest.

Checks: `python -B -m unittest discover -s src/tests -p test_resnet20.py`.

- `helper_functions.py`: `train_step`, `test_step`, `summarize_training_time`.
  `train_step` returns loss, percentage accuracy, and training_seconds.
  Timing covers the epoch loop (data, transfers, forward/backward passes,
  updates); CUDA is synchronized before and after measurement.
  `test_step` returns loss, percentage accuracy, and confusion_counts as a
  list of lists (true classes in rows, predicted classes in columns).
  The number of classes is an argument. Use a scalar loss averaged per sample,
  such as unweighted CrossEntropyLoss. The timing summary ignores historical
  epochs without training_seconds.
- `models.py`: CustomResNet50 for maps (in_channels=1) or RGB (3).
  By default, it trains conv1/fc and freezes BatchNorm; conv1 is always
  reinitialized.

Configuration: the CONFIG dictionary in the initial cell of v2v3_ResNet50.ipynb.
Paths and experiment choices remain in the notebook; config.py has been removed.
The notebook manages the epoch loop, normalization, plots, and checkpoints;
it uses test_step for evaluation and normalizes the confusion matrix for plotting.
NEW_LR still overrides the initial learning rate if that cell is executed.

For Colab, copy src/ml_setup to the Drive root specified by the notebook, or
set SOURCE_ROOT to the src directory of a clone. Restart the kernel after
modifying modules. v0_ResNet50.ipynb also uses the shared helpers and model
with in_channels=3. RGB configuration and paths remain in its CONFIG dictionary.

## Inference

v0_inference.ipynb and v2v3_inference.ipynb use CONFIG, CustomResNet50 with
pretrained=False, and test_step(..., return_predictions=True). Version, classes,
and normalization are still derived from the checkpoint. The optional flag
returns NumPy probabilities, targets, and predictions arrays in loader order;
training does not collect them. evaluation_seconds measures evaluation and
result collection, including data and transfers, but excluding plots/exports.
Per-class metrics, figures, and JSON/CSV/NPZ saving remain in the notebooks.
TensorBoard is opened manually; its export remains optional.
