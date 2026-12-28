### Brief Explanation 

Our main goal is to reconstruct a 3D object (in our case, a church) from a given set of multi-view images.

In this version, we implement an incremental Structure-from-Motion (SfM) pipeline powered by pretrained neural networks for image retrieval (finding similar image pairs), local keypoint detection, and descriptor matching.

To see the full pipeline and reconstruction results in action, check out incremental_sfm(NN).ipynb.

### Acknowledgments & Focus
* Built upon open-source baseline pipelines from the Kaggle Image Matching Challenge community.
* Personal learning focus: epipolar geometry, camera pose estimation, experimenting with OpenCV methods, Bundle Adjustment, and hyperparameter tuning for multi-view 3D reconstruction.

### Reconstruction Preview

| Input Multi-View Image | Reconstructed 3D Point Cloud(ALIKED+LightGLUE) |
| :---: | :---: |
| <img src="images/00001.png" width="380"> | <img src="ALIKED+LightGLUE_result.png" width="380"> |
