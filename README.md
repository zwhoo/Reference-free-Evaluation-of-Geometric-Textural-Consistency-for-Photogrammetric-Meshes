# PLY Model Geometric Quality Assessment Toolkit

This is a Python toolkit for evaluating 3D model geometric quality. It calculates IoU (Intersection over Union) metrics by comparing edge matching between 3D models and texture images, and performs visualization coloring on the models.

##  Feature Overview

This toolkit contains four main scripts that form a complete processing workflow:

1. **Auto_Read_PLY_and_Texture.py** - Geometric metrics evaluation
2. **csv.py** - Statistical analysis
3. **Copy_PLY_to_CSV_Folder.py** - File organization
4. **Color_PLY_by_IoU.py** - IoU coloring visualization

##  Environment Dependencies

```bash
pip install numpy pandas scipy matplotlib opencv-python plyfile
```

##  Usage Workflow

### Step 1: Geometric Metrics Evaluation

Run `Auto_Read_PLY_and_Texture.py` to calculate IoU values for each face.

**Main Configuration Parameters:**
```python
INPUT_ROOT_DIR = r"Your PLY files directory"
OUTPUT_ROOT_DIR = r"Output results directory"
```

**Output Content:**
- CSV files: Contains metrics such as IoU values, area, and edge pixel counts for each face
- Intermediate images (optional): Display edge detection and matching results

### Step 2: CSV Data Processing

Run `csv.py` for post-processing and statistical analysis of CSV files.

**Main Configuration Parameters:**
```python
RESULTS_ROOT_DIR = r"Output directory from Step 1"
OUTPUT_BASE_DIR = r"Processed CSV save directory"
```

**Functions:**
- Set IoU to 1.0 for rows where Es_px=0
- Calculate statistical information (mean, standard deviation, skewness, kurtosis, etc.)
- Generate statistical summary file `Statistics.csv`

### Step 3: File Organization

Run `Copy_PLY_to_CSV_Folder.py` to copy PLY files to the corresponding directories.

**Main Configuration Parameters:**
```python
root_dir = r"Root directory path"
```

### Step 4: PLY File Coloring

Run `Color_PLY_by_IoU.py` to perform color mapping on the model based on IoU values.

**Main Configuration Parameters:**
```python
INPUT_ROOT_DIR = r"Processed CSV directory"
OUTPUT_ROOT_DIR = r"Colored PLY save directory"
COLORMAP_NAME = 'turbo'  # Colormap name
```

**Output:**
- PLY files with color, where color reflects IoU value magnitude

##  Output Description

### CSV File Column Description
- `face_idx_ply`: Face index in PLY file
- `IoU`: Intersection over Union metric (0-1, higher is better)
- `Area_3D`: Face area in 3D space
- `P_px`: Precise edge pixel count
- `L1_px`: Model edge pixel count (after dilation)
- `Es_px`: Texture edge pixel count within search area

### Statistics File
`Statistics.csv` contains comprehensive statistical information for each model:
- Mean, standard deviation, minimum, maximum
- Quartiles (25%, 50%, 75%)
- Skewness, kurtosis
- Area-weighted mean IoU

##  Color Mapping

IoU values are mapped to colors using colormaps:
- **Red/Warm colors**: High IoU values (good matching)
- **Blue/Cool colors**: Low IoU values (poor matching)

Available colormaps: 'turbo', 'viridis', 'plasma', 'inferno', 'magma', 'cividis', etc.

##  Core Algorithm

IoU calculation formula:
```
FIoU = |L₁ ∩ E| / |P ∪ Eₛ|
```

Where:
- **P**: 1-pixel precise edge
- **L₁**: Model edge (P after dilation)
- **E**: Texture image edge
- **Eₛ**: Texture edge within search area

##   Notes

1. PLY files must contain texture coordinates (texcoord) and texture file references
2. Ensure texture image files are in the same directory as PLY files
3. Processing large files may take considerable time
4. Intermediate image saving has a limit (default 100 images)

##   FAQ

**Q: Cannot find texture files?**
A: Check if the TextureFile path in the PLY file header is correct, and whether texture images are in the same directory.

**Q: Abnormal IoU values?**
A: Check if Canny edge detection parameters are appropriate, adjust canny_low_thresh and canny_high_thresh if needed.

**Q: Empty output?**
A: Check if the input directory contains valid PLY and CSV files, and check console error messages.

##   License

This project is for educational and research purposes only.
