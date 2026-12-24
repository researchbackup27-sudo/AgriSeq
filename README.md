# AgriSeq

Reference implementation for:

**Reading the Leaf or Reading the Clock? What Test Accuracy Hides in Leaf Disease Classification**

Leaf photos are taken in bursts, seconds apart, so a random split puts photos of the same session into
training and test sets. The clock copies the label of the training photo closest in time and never opens an
image. It does well where one disease is photographed at a time: there, the disease can be read from the
session. A low value does not clear a dataset. How much accuracy a network loses on new sessions has to be
measured with a split that keeps sessions together (`session_folds`).

## Check your own dataset

Put one path per line into a text file, with the class as the folder before the file name, for example
`Healthy/IMG_20241104_101500.jpg`, and run

```
pip install -r requirements.txt
python agriseq.py names.txt
```

It prints the balanced accuracy of the clock and the accuracy of guessing and, for names with capture times,
the number of capture sessions and the fewest sessions that any class has. It also names the classes with at
least 20 photos that could not be scored because fewer than 20 of them have a usable name. File names need a full date and time, or
a camera number that does not restart in every class. Write the paths relative to the dataset folder, since words
such as `augmented` or `flip` in a path mark a copy. No photo is opened.

## Contents

- `agriseq.py`: the methods described in the paper: capture times from file names and from photos, the clock
  and the clock on rounded times, capture sessions, random and session-kept folds, the paired test with and
  without session neighbors, training sets from few or many sessions, the prediction of the capture time from
  image features, the training of the last layer with the four optimizer schedules, the size of a choice,
  changed diagnoses and averaged layers, intervals from resampling sessions, the frozen networks and their
  features, export to Keras, TensorFlow Lite and ONNX, staged start-up timing, the Edge-Efficiency Score, and the
  audit rules for a list of file names, with the test for two datasets that hold the same photos.
- `demo.py`: runs the checks on synthetic data and compares the implementation with direct calculations.
  It needs no photos and no TensorFlow, downloads nothing, and takes a few seconds.

```
python demo.py
```

The functions for the networks, the export and the timing need TensorFlow, and the ONNX functions also
tf2onnx and onnxruntime (tf2onnx 1.16 needs NumPy below version 2); `build_extractor` loads ImageNet
weights through Keras by default.

## Datasets

All datasets are public. IDBGL (black gram): https://doi.org/10.17632/z55yrbmn2d.3. BDRubberLeaf, version 2
(rubber): https://doi.org/10.17632/4kjz78m7x5.2. The 44 audited datasets and the 25 with times stored
inside the photos are on Mendeley Data under the identifiers listed in the Supplementary Material of the paper.
