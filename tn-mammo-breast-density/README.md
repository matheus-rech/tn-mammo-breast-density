# TNMammo Dataset

## Overview
The TNMammo dataset is a Vietnamese mammogram dataset collected from Thong Nhat Hospital (Ho Chi Minh City, Vietnam) between January 2022 and June 2024.  
It consists of 676 exams with four standard mammography views per case (left CC, left MLO, right CC, right MLO).  
Each case is annotated with breast density (A–D) and age information.  

The dataset aims to support research in breast cancer screening, classification, and diagnostic model development, particularly focusing on breast density.

---

## Dataset Structure
The dataset is organized as follows:

```
datasets/
└── TNMammo/
    ├── images/
    │   └── ID/
    │       ├── left_cc.jpg
    │       ├── left_mlo.jpg
    │       ├── right_cc.jpg
    │       └── right_mlo.jpg
    └── TNMammo_labels.csv
```

- images/  
  Contains 676 subdirectories, each corresponding to one exam.  
  Each folder is named with an encrypted patient ID and contains four JPEG files:  
  - `left_cc.jpg`  
  - `left_mlo.jpg`  
  - `right_cc.jpg`  
  - `right_mlo.jpg`

- TNMammo_labels.csv  
  Annotation file containing metadata for each case:
  - `ID`: Encrypted patient or case identifier.  
  - `Labels`: Breast density category (`A`, `B`, `C`, `D`).  
  - `Age`: Age of the patient (18–91 years).

---

## Usage Notes
The dataset can be used for a variety of machine learning and medical imaging applications, including:

### Preprocessing Recommendations
- Normalize images and resize them to match model input requirements.  

### Potential Applications
- Supervised Learning: Classification of breast density categories (A–D).  
- Feature Extraction: Analysis of features related to breast density.  
- Multi-View Analysis: Fusion of four standard views per case to improve prediction accuracy.  

### Considerations
- Ensure proper data splitting (train/validation/test) to avoid data leakage.  
- Follow ethical and legal guidelines when applying the dataset in research.  

---

## Known Limitations
- Dataset size: 676 exams may be insufficient for training very deep models.  
- Label scope: Only breast density labels (A–D) are provided. No lesion or abnormality annotations.  
- Modality limitation: Only mammography images are included (no ultrasound/MRI).  
- Population diversity: Data comes from a single hospital, which may limit demographic and device generalization.

---

## Release Notes
- This is the first public release of the TNMammo dataset.  

---

## Ethics
- The dataset has received ethical approval from the Thong Nhat Hospital Ethics Committee.  
- Certificate of Approval: No. 43/2024/CN-BVTN-HDDD, signed in Ho Chi Minh City on 04 March 2024.  
- All data complies with local regulations on medical data collection and sharing.  

---

## Acknowledgements
We would like to thank:  
- Thong Nhat HospitaL for providing the mammography data.  
- AISIA Research Lab, University of Science, VNU-HCM for technical support.  
- Tan Tao University for collaboration in experiments and research algorithms.  
