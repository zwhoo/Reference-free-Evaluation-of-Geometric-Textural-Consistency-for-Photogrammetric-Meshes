import os
import cv2
import numpy as np
from pathlib import Path
from plyfile import PlyData
import time
import csv
import matplotlib.pyplot as plt


# ============================================================================
# Part 1: File Discovery and Directory Management Functions
# ============================================================================

def discover_ply_files(root_dir, recursive=True):
    """
    Automatically discover all PLY files in root_dir.

    Args:
        root_dir: Input root directory
        recursive: Whether to recursively search subdirectories

    Returns:
        List of tuples (ply_file_path, relative_dir_path, filename_without_ext)
    """
    root_path = Path(root_dir)
    if not root_path.exists():
        print(f"❌ Error: Input directory does not exist: {root_dir}")
        return []

    ply_files = []

    try:
        if recursive:
            # Recursively traverse all subdirectories
            pattern = root_path.rglob("*.ply")
            print(f"ℹ️  Recursively searching for PLY files in {root_dir}...")
        else:
            # Traverse only one level directory
            pattern = root_path.glob("*.ply")
            print(f"ℹ️  Searching for PLY files in {root_dir} (non-recursive)...")

        for ply_file in pattern:
            relative_dir = ply_file.parent.relative_to(root_path)
            # Convert Path object to string to handle Windows paths
            relative_dir_str = str(relative_dir) if str(relative_dir) != "." else "root"
            ply_files.append((str(ply_file), relative_dir_str, ply_file.stem))

        ply_files = sorted(ply_files)
        return ply_files

    except Exception as e:
        print(f"❌ Error searching for PLY files: {e}")
        return []


def get_output_dir_for_ply(ply_file_path, input_root, output_root, strategy="mirror"):
    """
    Generate output directory based on input file path and strategy.

    Args:
        ply_file_path: Full path to the PLY file
        input_root: Input root directory
        output_root: Output root directory
        strategy:
            - "mirror": Mirror input directory structure to output directory
            - "flat": All outputs under output_root, create subdirectories by filename

    Returns:
        Output directory path (created)
    """
    ply_path = Path(ply_file_path)
    input_root_path = Path(input_root)
    output_root_path = Path(output_root)

    try:
        if strategy == "mirror":
            # Mirror input directory structure
            relative_dir = ply_path.parent.relative_to(input_root_path)
            output_dir = output_root_path / relative_dir
        elif strategy == "flat":
            # Flat output: create subdirectories by filename
            model_name = ply_path.stem
            output_dir = output_root_path / model_name
        else:
            raise ValueError(f"Unknown output strategy: {strategy}, should be 'mirror' or 'flat'")

        os.makedirs(output_dir, exist_ok=True)
        return str(output_dir)

    except Exception as e:
        print(f"❌ Error creating output directory: {e}")
        return None


def print_processing_summary(ply_files, input_root, output_root, strategy, recursive):
    """Print processing summary information."""
    print(f"\n{'=' * 70}")
    print(f"📊 File Discovery Summary")
    print(f"{'=' * 70}")
    print(f"  Input root directory:    {input_root}")
    print(f"  Output root directory:    {output_root}")
    print(f"  Output strategy:      {strategy} ({'Mirror directory structure' if strategy == 'mirror' else 'Flat output'})")
    print(f"  Search mode:      {'Recursively search all subdirectories' if recursive else 'Search only one level directory'}")
    print(f"  PLY files found: {len(ply_files)}")
    print(f"{'=' * 70}\n")

    if ply_files:
        print("📋 File list to be processed:")
        for i, (ply_path, rel_dir, filename) in enumerate(ply_files, 1):
            print(f"  [{i:3d}] {rel_dir:30s} → {filename}.ply")
        print()
    else:
        print("⚠️  No PLY files found, program will exit.\n")


# ============================================================================
# Part 2: Helper Functions
# ============================================================================

def extract_texture_files_from_header(ply_file_path):
    """Extract TextureFile lines from PLY file header and return list of texture filenames."""
    texture_files = []
    try:
        with open(ply_file_path, 'rb') as f:
            for line_bytes in f:
                if line_bytes.strip().lower() == b"end_header":
                    break
                line_str = ""
                try:
                    line_str = line_bytes.decode('utf-8').strip()
                except UnicodeDecodeError:
                    try:
                        line_str = line_bytes.decode('ascii').strip()
                    except UnicodeDecodeError:
                        continue
                if line_str.startswith("comment TextureFile"):
                    parts = line_str.split()
                    if len(parts) >= 3:
                        texture_files.append(parts[2].strip('\"'))
    except FileNotFoundError:
        print(f"❌ Error: PLY file '{ply_file_path}' not found.")
    except Exception as e:
        print(f"❌ Error reading PLY file header: {e}")
    return texture_files


def calculate_triangle_area_3d(p1, p2, p3):
    """Calculate the area of a triangle defined by three vertices in 3D space."""
    v1 = np.asarray(p2) - np.asarray(p1)
    v2 = np.asarray(p3) - np.asarray(p1)
    cross_product = np.cross(v1, v2)
    return 0.5 * np.linalg.norm(cross_product)


def _generate_intermediate_masks(roi_h, roi_w, triangle_local_coords_int, canny_roi_uint8, l1px_kernel, s_kernel,
                                 s_iterations):
    """
    Generate all intermediate masks based on parameterized dilation kernel and iteration count.

    Symbol correspondence:
    - P: edge_1px (1-pixel precise edge)
    - L₁: model_edge_L1 (tolerance buffer after dilating P)
    - S: search_area_S (search area)
    - E: canny edge (texture image edge)
    - Eₛ: canny_in_S (texture edge within search area S)
    """
    masks = {}
    triangle_local_coords_cv = triangle_local_coords_int.astype(np.int32)

    # 1. Create 1-pixel precise edge P
    edge_1px_roi = np.zeros((roi_h, roi_w), dtype=np.uint8)
    cv2.polylines(edge_1px_roi, [triangle_local_coords_cv], isClosed=True, color=255, thickness=1)
    masks['P'] = edge_1px_roi

    # 2. Generate model edge L₁ (dilate P with 3×3 kernel)
    if l1px_kernel is not None and np.any(edge_1px_roi):
        masks['L1'] = cv2.dilate(edge_1px_roi, l1px_kernel, iterations=1)
    else:
        masks['L1'] = edge_1px_roi.copy()

    # If model edge L₁ is empty, subsequent masks depending on it are also empty
    if not np.any(masks['L1']):
        masks['S'] = np.zeros_like(edge_1px_roi)
        masks['Es'] = np.zeros_like(edge_1px_roi)
        masks['L1_intersect_E'] = np.zeros_like(edge_1px_roi)
        masks['P_intersect_E'] = np.zeros_like(edge_1px_roi)
        masks['P_intersect_Es'] = np.zeros_like(edge_1px_roi)
        return masks

    # 3. Generate search area S
    dilated_for_s = edge_1px_roi
    if s_kernel is not None and s_iterations > 0 and np.any(edge_1px_roi):
        dilated_for_s = cv2.dilate(edge_1px_roi, s_kernel, iterations=s_iterations)

    fill_mask = np.zeros_like(edge_1px_roi)
    cv2.fillPoly(fill_mask, [triangle_local_coords_cv], 255)
    masks['S'] = cv2.bitwise_or(dilated_for_s, fill_mask)

    # 4. Calculate Canny edge E within S
    masks['Es'] = cv2.bitwise_and(masks['S'], canny_roi_uint8)

    # 5. Calculate L₁ ∩ E (for numerator)
    masks['L1_intersect_E'] = cv2.bitwise_and(masks['L1'], canny_roi_uint8)

    # 6. Calculate P ∩ E (for Precision calculation)
    masks['P_intersect_E'] = cv2.bitwise_and(masks['P'], canny_roi_uint8)

    # 7. Calculate P ∩ Eₛ (for correct union denominator) - intersection of P with edges within search area
    masks['P_intersect_Es'] = cv2.bitwise_and(masks['P'], masks['Es'])

    return masks


def _save_matplotlib_group_image(masks_dict, canny_roi, save_path, title_info):
    """Save multiple mask images and Canny ROI as a composite image using Matplotlib."""
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axs = plt.subplots(2, 3, figsize=(12, 8))
    fig.suptitle(title_info, fontsize=12)
    axs_flat = axs.flatten()

    plot_items = {
        "1. Canny ROI (E)": canny_roi,
        "2. 1px Edge (P)": masks_dict.get('P'),
        "3. Model Edge (L₁)": masks_dict.get('L1'),
        "4. Search Area (S)": masks_dict.get('S'),
        "5. L₁ ∩ E (Overlap)": masks_dict.get('L1_intersect_E'),
        "6. Eₛ in S": masks_dict.get('Es')
    }

    for i, (title, img) in enumerate(plot_items.items()):
        ax = axs_flat[i]
        if img is not None and img.ndim == 2:
            ax.imshow(img, cmap='gray', vmin=0, vmax=255)
        else:
            fallback_shape = canny_roi.shape if canny_roi is not None else (100, 100)
            ax.imshow(np.zeros(fallback_shape, dtype=np.uint8), cmap='gray', vmin=0, vmax=255)
        ax.set_title(title, fontsize=9)
        ax.axis('off')

    for i in range(len(plot_items), len(axs_flat)):
        axs_flat[i].axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    try:
        plt.savefig(save_path, dpi=100)
    except Exception as e:
        print(f"   ⚠️  Warning: Failed to save composite image {save_path}: {e}")
    finally:
        plt.close(fig)


# ============================================================================
# Part 3: Core Processing Logic (Using Correct Calculation Flow)
# ============================================================================

def _process_single_face(face_record, face_idx, tex_idx, tex_filename, tex_dims, all_vertices, canny_global, config,
                         kernels):
    """
    Process a single face (triangle) and calculate its geometric metrics.

    Formula Eq.(2):
    FIoU = |L₁ ∩ E| / |P ∪ Eₛ|
         = |L₁ ∩ E| / (|P| + |Eₛ| - |P ∩ Eₛ|)
    """
    tex_width, tex_height = tex_dims
    has_vertex_indices = 'vertex_indices' in face_record.dtype.names and all_vertices is not None

    # 1) UV -> pixels
    try:
        tex_coords_flat = face_record['texcoord']
        if not isinstance(tex_coords_flat, np.ndarray) or len(tex_coords_flat) < 6:
            return None

        uv_pixels = np.array(
            [(tex_coords_flat[i * 2] * tex_width, (1.0 - tex_coords_flat[i * 2 + 1]) * tex_height) for i in range(3)])
        uv_pixels_int = np.round(uv_pixels).astype(np.int32)

        if not (np.all(uv_pixels_int >= 0) and np.all(uv_pixels_int[:, 0] < tex_width) and np.all(
                uv_pixels_int[:, 1] < tex_height)):
            return None
    except Exception:
        return None

    # 2) 3D area
    area_3d = 0.0
    if has_vertex_indices:
        try:
            vert_indices = face_record['vertex_indices']
            if isinstance(vert_indices, np.ndarray) and len(vert_indices) == 3 and all(
                    idx < len(all_vertices) for idx in vert_indices):
                p0, p1, p2 = all_vertices[vert_indices]
                area_3d = calculate_triangle_area_3d(p0, p1, p2)
        except Exception:
            pass

    # 3) ROI & masks
    try:
        min_coords = np.min(uv_pixels_int, axis=0)
        max_coords = np.max(uv_pixels_int, axis=0)
        padding = config["roi_padding"]
        roi_x_start, roi_y_start = np.maximum(0, min_coords - padding)
        roi_x_end, roi_y_end = np.minimum([tex_width, tex_height], max_coords + padding + 1)

        if roi_x_start >= roi_x_end or roi_y_start >= roi_y_end:
            return None

        roi_w, roi_h = roi_x_end - roi_x_start, roi_y_end - roi_y_start
        triangle_local_coords = uv_pixels_int - [roi_x_start, roi_y_start]

        canny_roi = canny_global[roi_y_start:roi_y_end, roi_x_start:roi_x_end]
        masks = _generate_intermediate_masks(roi_h, roi_w, triangle_local_coords, canny_roi, kernels['l1px'],
                                             kernels['s'], config["s_iterations"])

        # Pixel counts for symbols
        metrics = {
            'P_px': np.sum(masks['P'] == 255),
            'L1_px': np.sum(masks['L1'] == 255),
            'S_px': np.sum(masks['S'] == 255),
            'Es_px': np.sum(masks['Es'] == 255),
            'L1_E_px': np.sum(masks['L1_intersect_E'] == 255),  # |L₁ ∩ E|
            'P_E_px': np.sum(masks['P_intersect_E'] == 255),  # |P ∩ E|
            'P_Es_px': np.sum(masks['P_intersect_Es'] == 255)  # |P ∩ Eₛ| for union
        }

        # When |Eₛ| = 0, it means no texture edges in the search area (homogeneous region)
        # In this case, geometric segmentation perfectly matches the featureless state, IoU = 1.0
        if metrics['Es_px'] == 0:
            iou = 1.0
            union_px = metrics['P_px']
        else:
            # Formula Eq.(2): |P ∪ Eₛ| = |P| + |Eₛ| - |P ∩ Eₛ|
            union_px = metrics['P_px'] + metrics['Es_px'] - metrics['P_Es_px']
            union_px = max(0, union_px)

            # IoU = |L₁ ∩ E| / |P ∪ Eₛ|
            iou = (metrics['L1_E_px'] / union_px) if union_px > 0 else 0.0

            # IoU > 1.0 should not theoretically occur, but safety check is retained
            if iou > 1.0:
                print(f"   Warning: Detected abnormal IoU={iou:.4f} (face {face_idx}), limited to 1.0")
                iou = 1.0

        # Return only required fields
        return {
            'face_record': {
                'tex_idx': tex_idx,
                'tex_file': os.path.basename(tex_filename),
                'face_idx_ply': face_idx,
                'Area_3D': round(area_3d, 6),
                'P_px': int(metrics['P_px']),
                'L1_px': int(metrics['L1_px']),
                'S_px': int(metrics['S_px']),
                'Es_px': int(metrics['Es_px']),
                'L1_E_px': int(metrics['L1_E_px']),
                'P_E_px': int(metrics['P_E_px']),
                'Union_px': int(union_px),
                'IoU': round(iou, 4),
                'tri_id_tex': 0  # Will be set later
            },
            'masks_for_saving': masks,
            'canny_roi_for_saving': canny_roi,
            'roi_dims': (roi_w, roi_h)
        }

    except Exception as e:
        print(f"   Warning: Error processing face {face_idx}: {e}")
        return None


def evaluate_geometric_metrics(ply_file_path, output_base_dir, config, pd_module=None):
    """Main evaluation function, performs geometric metric evaluation using correct calculation flow."""
    model_name = os.path.splitext(os.path.basename(ply_file_path))[0]
    print(f"\n{'=' * 70}")
    print(f"🔄 Starting model evaluation: {model_name}")
    print(f"{'=' * 70}")
    print(f"   📁 Output directory: {output_base_dir}")
    print(f"   ⚙️  Parameters: Canny[{config['canny_low_thresh']}, {config['canny_high_thresh']}], "
          f"ROI_padding={config['roi_padding']}, L1_kernel={config['l1px_kernel_str']}, "
          f"S_kernel={config['s_kernel_str']}")

    overall_start_time = time.time()

    # --- 1. Initialization and loading ---
    texture_filenames = extract_texture_files_from_header(ply_file_path)
    if not texture_filenames:
        print(f"❌ Error: Cannot extract texture filenames from PLY file header. Skipping.")
        return

    try:
        plydata = PlyData.read(ply_file_path)
    except Exception as e:
        print(f"❌ Error: Failed to read PLY file '{ply_file_path}': {e}. Skipping.")
        return

    # Set morphological kernels
    kernel_map = {
        "none": None,
        "3x3_cross": cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
        "3x3_rect": cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        "5x5_rect": cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
        "7x7_rect": cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)),
    }
    kernels = {
        'l1px': kernel_map.get(config["l1px_kernel_str"]),
        's': kernel_map.get(config["s_kernel_str"])
    }

    # Extract vertex and face data
    try:
        vertex_element = plydata['vertex']
        all_vertices = np.vstack((vertex_element['x'], vertex_element['y'], vertex_element['z'])).T
    except (KeyError, ValueError):
        print(f"⚠️  Warning: PLY file '{model_name}' does not have 'vertex' element or data is incomplete.")
        vertex_element = None
        all_vertices = None

    try:
        faces_element = plydata['face']
        if 'texcoord' not in [p.name for p in faces_element.properties]:
            print(f"❌ Error: PLY file '{model_name}' face data is missing 'texcoord' attribute. Skipping.")
            return
    except KeyError:
        print(f"❌ Error: PLY file '{model_name}' does not have 'face' element. Skipping.")
        return

    # --- 2. Prepare output ---
    results_list = []
    saved_img_count = 0
    img_dir_root = ""

    if config["save_intermediate_images"]:
        img_dir_root = os.path.join(output_base_dir, f"Intermediate_Images_{model_name}")
        os.makedirs(img_dir_root, exist_ok=True)

    # --- 3. Main loop: Iterate through textures ---
    print(f"\n   📚 Found {len(texture_filenames)} texture files:")
    for i, tex in enumerate(texture_filenames, 1):
        print(f"      {i}. {tex}")

    for tex_idx, tex_filename in enumerate(texture_filenames):
        print(f"\n   {'─' * 65}")
        print(f"   📷 Processing texture [{tex_idx + 1}/{len(texture_filenames)}]: {tex_filename}")
        print(f"   {'─' * 65}")

        tex_path = os.path.join(os.path.dirname(ply_file_path), tex_filename)
        if not os.path.exists(tex_path):
            print(f"      ⚠️  Texture file not found: {tex_path}. Skipping this texture.")
            continue

        texture_img = cv2.imread(tex_path)
        if texture_img is None:
            print(f"      ❌ Cannot load texture with OpenCV: {tex_path}. Skipping.")
            continue

        tex_dims = texture_img.shape[:2][::-1]  # (width, height)
        print(f"      ℹ️  Texture size: {tex_dims[0]} × {tex_dims[1]} pixels")

        gray_texture = cv2.cvtColor(texture_img, cv2.COLOR_BGR2GRAY)
        canny_global = cv2.Canny(gray_texture, config["canny_low_thresh"], config["canny_high_thresh"])

        triangles_in_tex = 0
        processed_faces = 0

        # --- 4. Sub-loop: Iterate through faces ---
        for face_idx, face in enumerate(faces_element):
            # 'texnumber' attribute may not exist, need safe check
            if 'texnumber' in face.dtype.names and int(face['texnumber']) != tex_idx:
                continue

            processed_faces += 1
            result = _process_single_face(face, face_idx, tex_idx, tex_filename, tex_dims, all_vertices, canny_global,
                                          config, kernels)

            if result and result['face_record']['L1_px'] > 0:
                triangles_in_tex += 1
                result['face_record']['tri_id_tex'] = triangles_in_tex
                rec = result['face_record']
                results_list.append(rec)

                # Save intermediate images
                if config["save_intermediate_images"] and saved_img_count < config["max_intermediate_images_to_save"]:
                    roi_w, roi_h = result['roi_dims']
                    if roi_w >= 5 and roi_h >= 5:
                        safe_tex_dirname = f"texture_{tex_idx}_{os.path.splitext(tex_filename)[0]}"
                        img_save_dir = os.path.join(img_dir_root, safe_tex_dirname)
                        os.makedirs(img_save_dir, exist_ok=True)

                        save_path = os.path.join(img_save_dir, f"face_{face_idx}_summary.png")
                        title = (f"Face {face_idx} (Texture {tex_idx}) | IoU: {rec['IoU']:.4f}\n"
                                 f"L1_px:{rec['L1_px']}, Es_px:{rec['Es_px']}, "
                                 f"L1∩E:{rec['L1_E_px']}, P∩E:{rec['P_E_px']}, "
                                 f"Area3D:{rec['Area_3D']:.2e}")
                        _save_matplotlib_group_image(result['masks_for_saving'], result['canny_roi_for_saving'],
                                                     save_path, title)
                        saved_img_count += 1

        print(f"      ✅ Processed {processed_faces} faces, extracted {triangles_in_tex} valid faces.")

    # --- 5. Result summary and output ---
    print(f"\n{'=' * 70}")
    print(f"📊 Global geometric metrics for model '{model_name}'")
    print(f"{'=' * 70}")

    if not results_list:
        print("❌ Error: No valid faces to process for this model, cannot calculate any metrics.")
        return

    print(f"   ✓ Total valid faces: {len(results_list)}")

    # Save CSV - only keep specified fields
    csv_path = os.path.join(output_base_dir, f"{model_name}.csv")
    try:
        # Only keep specified fields
        fieldnames = ['tex_idx', 'tex_file', 'face_idx_ply', 'Area_3D',
                      'P_px', 'L1_px', 'S_px', 'Es_px', 'L1_E_px', 'P_E_px',
                      'Union_px', 'IoU', 'tri_id_tex']

        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            # Only write data for specified fields
            for rec in results_list:
                filtered_rec = {field: rec[field] for field in fieldnames if field in rec}
                writer.writerow(filtered_rec)
        print(f"   ✓ Per-triangle detailed metrics saved: {csv_path}")
    except (IOError, IndexError) as e:
        print(f"   ❌ Failed to save CSV file: {e}")

    # Calculate and print global statistics
    if results_list:
        iou_values = [rec['IoU'] for rec in results_list]
        iou_mean = np.mean(iou_values) if iou_values else 0.0

        print(f"\n   📈 Global average IoU: {iou_mean:.4f}")
        print(f"   📈 Valid face count: {len(results_list)}")

    # Pandas statistics (optional)
    if pd_module and results_list:
        try:
            df = pd_module.DataFrame(results_list)
            print("\n   📋 Per-triangle IoU statistical description:")
            print("   " + df['IoU'].describe().to_string().replace('\n', '\n   '))
        except Exception as e:
            print(f"   ⚠️  Error performing statistics with Pandas: {e}")

    elapsed_time = time.time() - overall_start_time
    print(f"\n   ⏱️  Processing time: {elapsed_time:.2f} seconds")
    print(f"{'=' * 70}\n")


# ============================================================================
# Part 4: Main Program Entry
# ============================================================================

if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("🚀 Geometric Metrics Evaluation Tool - Fully Automated Version")
    print("=" * 70)

    # Load pandas
    pd_module = None
    try:
        import pandas as pd

        pd_module = pd
        print("✅ pandas library loaded, detailed statistics will be performed.\n")
    except ImportError:
        print("⚠️  pandas library not installed, detailed statistical analysis will be skipped.\n")

    # ========== 🔧 Configuration section (user needs to modify) ==========

    # Input root directory - folder containing PLY files (can have multiple subdirectories)
    DATA_ROOT = r"C:\Users\12397\Desktop\SFH"

    # Output root directory - all results will be saved here
    OUTPUT_ROOT = r"C:\Users\12397\Desktop\SFH\results"

    # Output directory strategy
    # Option 1: "mirror" - Mirror input directory structure (recommended, easier to match)
    # Option 2: "flat"   - Flat output (all outputs under OUTPUT_ROOT, grouped by model name)
    OUTPUT_STRATEGY = "mirror"

    # Whether to recursively search subdirectories for PLY files
    # True  - Search for PLY files in DATA_ROOT and all subdirectories
    # False - Search only in DATA_ROOT one-level directory for PLY files
    RECURSIVE_SEARCH = True

    # Canny edge detection parameters
    EVALUATION_CONFIG = {
        "canny_low_thresh": 50,  # Canny low threshold
        "canny_high_thresh": 150,  # Canny high threshold
        "roi_padding": 10,  # Padding pixels around ROI

        # Morphological kernel options: "none", "3x3_cross", "3x3_rect", "5x5_rect", "7x7_rect"
        "l1px_kernel_str": "3x3_cross",  # L1 dilation kernel
        "s_kernel_str": "5x5_rect",  # S dilation kernel
        "s_iterations": 1,  # S dilation iteration count

        # Intermediate image saving
        "save_intermediate_images": True,  # Whether to save intermediate mask images
        "max_intermediate_images_to_save": 10  # Maximum number of intermediate images to save per model
    }

    # ========== End of configuration section ==========

    # Ensure output directory exists
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    # Discover all PLY files
    ply_files = discover_ply_files(DATA_ROOT, recursive=RECURSIVE_SEARCH)

    # Print summary
    print_processing_summary(ply_files, DATA_ROOT, OUTPUT_ROOT, OUTPUT_STRATEGY, RECURSIVE_SEARCH)

    if not ply_files:
        print("❌ No PLY files found, program exit.")
        exit(1)

    # Process each PLY file
    successful_count = 0
    failed_count = 0

    for file_idx, (ply_file_path, rel_dir, filename) in enumerate(ply_files, 1):
        print(f"\n[{file_idx}/{len(ply_files)}] Processing: {rel_dir}/{filename}.ply")

        # Get output directory for this file
        output_dir = get_output_dir_for_ply(ply_file_path, DATA_ROOT, OUTPUT_ROOT, OUTPUT_STRATEGY)

        if output_dir is None:
            print(f"❌ Cannot create output directory, skipping this file.")
            failed_count += 1
            continue

        try:
            evaluate_geometric_metrics(
                ply_file_path,
                output_dir,
                EVALUATION_CONFIG,
                pd_module
            )
            successful_count += 1
        except Exception as e:
            import traceback

            print(f"❌ Uncaught serious error occurred while processing file: {e}")
            traceback.print_exc()
            failed_count += 1

    # Final summary
    print("\n" + "=" * 70)
    print("📋 Processing completed summary")
    print("=" * 70)
    print(f"✅ Successfully processed: {successful_count} files")
    print(f"❌ Failed processing: {failed_count} files")
    print(f"📊 Total: {len(ply_files)} files")
    print(f"📁 Results saved in: {OUTPUT_ROOT}")
    print("=" * 70 + "\n")