# Image Classification Using Random Forest

**Willis College – BIA 230, Assignment 11: Image Processing and Computer Vision**
**Author:** Tuzinde Mundende

## Project overview

This project builds a machine learning model that sorts images into five categories: **dalmatian, dollar_bill, pizza, soccer_ball and sunflower**. It uses a Random Forest classifier tuned with GridSearchCV, then compares it with a Support Vector Machine (SVM).

The notebook covers:

1. **Preprocessing.** Loads the images, converts them from BGR to RGB, resizes them to 64×64, scales pixel values to 0–1, flattens each image to 12,288 features, and makes a stratified 80/20 train/test split.
2. **Random Forest.** Runs GridSearchCV over `n_estimators`, `max_depth`, `min_samples_split` and `min_samples_leaf` with 3-fold cross-validation.
3. **Evaluation.** Reports accuracy, a classification report and a confusion matrix.
4. **Feature importance.** Shows a bar chart of the top 20 pixel features and a pixel importance heat map.
5. **Prediction on new images.** A `predict_image()` function applies the same preprocessing as training.
6. **Bonus.** Trains an SVM (with StandardScaler) using GridSearchCV and compares it with the Random Forest.

## Dataset

The dataset is `images.zip`, with 309 JPG images in 5 class folders:

| Class | Images |
|---|---|
| dalmatian | 67 |
| dollar_bill | 51 |
| pizza | 52 |
| soccer_ball | 54 |
| sunflower | 85 |

## Results

| Model | Test Accuracy | Macro F1 | CV Accuracy |
|---|---|---|---|
| Random Forest | 0.71 | 0.70 | 0.74 |
| SVM (RBF, C=10) | 0.79 | 0.78 | 0.78 |

- **Best Random Forest parameters:** `n_estimators=200`, `max_depth=None`, `min_samples_split=5`, `min_samples_leaf=1`
- **Feature importance:** the most useful pixels are in the centre of the image, and the blue channel carries about 56% of total importance.
- **Comparison:** SVM did better on raw pixel features. Sunflower was the easiest class to recognise and pizza the hardest.

## How to run the notebook

1. Open `Assignment11_Image_Classification_RF.ipynb` in [Google Colab](https://colab.research.google.com/). Use **File → Open notebook → GitHub** and paste this repository's URL.
2. Upload `images.zip` using the **Files** panel on the left (folder icon → upload).
3. Click **Runtime → Run all**. The code unzips the data automatically, and the full run takes about 2 minutes on a CPU runtime.
4. Charts are shown in the notebook and saved to a `figures/` folder.

To classify your own image, upload it and run:

```python
label, confidence = predict_image("your_image.jpg")
print(label, confidence)
```

## Requirements

Python 3 with `numpy`, `opencv-python`, `matplotlib` and `scikit-learn`. All of these come pre-installed in Google Colab.
