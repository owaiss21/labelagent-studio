# Demo dataset

Raw images for the one-sentence demo come from a public hard-hat dataset.

- Source: Hugging Face `Voxel51/hard-hat-detection` (FiftyOne packaging of the Kaggle "Hard Hat Detection" set, 5,000 images, PASCAL VOC boxes for Helmet / Person / Head).
- License: CC0 1.0 (public domain dedication, as stated on the dataset card).
- Use here: a random 200-image subset is given to the agent **without** its annotations. The original boxes are held back and used only to score the result (mAP of the model trained on the agent's labels).
- The images are not stored in this repository; `demo/fetch.md` (later) lists the exact subset seed.
