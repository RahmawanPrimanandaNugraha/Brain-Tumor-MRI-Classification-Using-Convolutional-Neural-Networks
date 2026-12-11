# Brain Tumor MRI Classification Using CNN

This project develops a deep learning image-classification model to detect and categorize brain tumors from MRI scans, supporting early-diagnosis research and medical-image analysis. It uses a TensorFlow/Keras convolutional neural network (CNN) with the Brain Tumor MRI Dataset from Kaggle: 7,200 MRI images across four classes: Glioma, Meningioma, Pituitary Tumor, and No Tumor.

The notebook manually prepares the image folders and train/validation/test splits, evaluates the model with accuracy and a classification report, and plots training/validation accuracy and loss. It exports TensorFlow SavedModel, TensorFlow Lite, and TensorFlow.js artifacts for deployment readiness. This is a research/educational project, not a medical diagnostic device.

## Results

Test set of 1,440 images, from the run saved in the notebook:

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Glioma | 0.99 | 0.80 | 0.89 |
| Meningioma | 0.81 | 0.94 | 0.87 |
| No tumor | 0.92 | 0.97 | 0.95 |
| Pituitary | 0.99 | 0.97 | 0.98 |

**Test accuracy: 92.08%.** The main weakness is glioma recall: about 1 in 5 glioma
images was assigned to another class.

The test split is drawn from the combined Kaggle `Training` and `Testing` folders,
so these numbers are not comparable with results on the original Kaggle test folder.

![Training and validation accuracy](docs/images/accuracy.png)

![Training and validation loss](docs/images/loss.png)

## Repository contents

| Path | Description |
| --- | --- |
| `Brain_Tumor_MRI_Classification_Using_Convolutional_Neural_Networks.ipynb` | End-to-end data preparation, training, evaluation, conversion, and optional single-image inference notebook. It includes a Google Colab launch badge. |
| `requirements.txt` | Python packages used to run the notebook. |
| `.gitignore` | Excludes local data, generated model artifacts, credentials, and common Python/Jupyter files. |

## Setup

Use Python with `pip`. From the repository directory, install the dependencies and start Jupyter:

```bash
python -m pip install -r requirements.txt
jupyter lab
```

Open `Brain_Tumor_MRI_Classification_Using_Convolutional_Neural_Networks.ipynb` and run the cells from top to bottom. Alternatively, open the notebook in Google Colab using its badge. The notebook uses IPython shell commands (`!`) for Kaggle downloads and TensorFlow.js conversion.

### Kaggle access and dataset

The notebook downloads `masoudnickparvar/brain-tumor-mri-dataset` with the Kaggle CLI, then extracts `brain-tumor-mri-dataset.zip` into `dataset/`. Configure Kaggle access before running the download cell, either with `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables or the Kaggle CLI's standard `kaggle.json` credentials file. In Colab, use Colab Secrets to provide credentials to the runtime. Never put Kaggle credentials in the notebook or commit them to the repository.

After extraction, the notebook expects this layout:

```text
dataset/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── pituitary/
│   └── notumor/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── pituitary/
    └── notumor/
```

The Kaggle dataset page reports a CC BY 4.0 attribution license. Review the dataset page and its terms when using or redistributing the data.

## Notebook workflow and outputs

The notebook copies the images from the Kaggle `Training` and `Testing` folders into `brain_dataset/`, then manually splits all images by class into `brain_split/train/`, `brain_split/val/`, and `brain_split/test/`. It first reserves 20% for testing and then takes 20% of the remaining images for validation, using `random_state=42` for both splits (an effective 64%/16%/20% train/validation/test split).

The CNN uses 224 × 224 RGB images and batches of 32. The notebook trains for 25 epochs, evaluates the test set, prints a classification report, and displays accuracy/loss plots; it does not save the plots to files. Generated artifacts are written relative to the notebook's working directory:

| Output | Contents |
| --- | --- |
| `saved_model/` | TensorFlow SavedModel exported from the trained model. |
| `model.tflite` | TensorFlow Lite model converted from `saved_model/`. |
| `tfjs_model/` | TensorFlow.js conversion of `saved_model/`. |
| `brain_dataset/` | Combined source images, grouped by the notebook's lowercase class names. |
| `brain_split/` | Manually created train, validation, and test image folders. |

The final notebook section is optional single-image inference. Its example loads `brain_split/test/glioma/Te-gl_101.jpg`; if that file is not present in your dataset copy, change `img_path` to an existing test image.

## License

The code is released under the MIT License, see [LICENSE](LICENSE). The Kaggle
dataset has its own license (reported as CC BY 4.0) and is not included here.
