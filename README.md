# Music Genre Classification with Epsilon-Complexity and Spectral Entropy

Do epsilon-complexity and spectral Rényi entropy features add useful information to conventional audio features for genre classification?

## Data
[Free Music Archive](https://github.com/mdeff/fma), Small subset: 8 genres, 30-second clips, predefined train/validation/test splits. Audio is not included here.

## Features (56)
- 42 conventional: time and spectrum statistics, frequency-band power, 13 MFCCs, rhythm
- 6 epsilon-complexity coefficients
- 8 spectral Rényi entropy statistics

## Held-out test results (SVM, 800 tracks)
| Features | Accuracy | Macro F1 |
|---|---|---|
| All (56) | 42.6% | 42.6% |
| Conventional (42) | 39.9% | 39.5% |
| Entropy + complexity (14) | 34.9% | 33.3% |

Final models were retrained on the training and validation splits together. Adding the new features gave a modest gain over conventional features; on their own they did worse.

## Layout
- `notebooks/audio_exploration.ipynb`: feature extraction
- `notebooks/complexity_entropy_classification.ipynb`: feature-set comparison
- `notebooks/genre_classification.ipynb`: model development and five-fold cross-validation
- `notebooks/final_evaluation.ipynb`: held-out test results
- `notebooks/epsilon_complexity.py`: epsilon-complexity code
- `src/`: audio feature extraction

## Running
Install with `pip install -r requirements.txt`, put FMA audio and metadata under `data/`, and run the notebooks from `notebooks/`.

The complexity features call a compiled macOS library, `ComplexityE/codegen/dll/complexML20/complexML20.dylib`, which is not included.

## Credit
The epsilon-complexity code builds on a MATLAB implementation provided by Dr. Alexandra Piryatinska.
# genre_classification
