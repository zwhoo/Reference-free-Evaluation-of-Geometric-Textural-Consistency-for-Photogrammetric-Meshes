import pandas as pd
import numpy as np
from plyfile import PlyData, PlyElement
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os
import traceback
from pathlib import Path


# ============================================================================
# File Discovery and Directory Management
# ============================================================================

def discover_ply_and_csv_pairs(root_dir, recursive=True):
    """
    Automatically discover PLY files and corresponding CSV file pairs in root_dir.

    Args:
        root_dir: Input root directory
        recursive: Whether to recursively search subdirectories

    Returns:
        List, each element is (ply_file_path, csv_file_path, relative_dir, filename)
    """
    root_path = Path(root_dir)
    if not root_path.exists():
        print(f"Error: Input directory does not exist: {root_dir}")
        return []

    file_pairs = []

    if recursive:
        search_pattern = root_path.rglob("*.ply")
    else:
        search_pattern = root_path.glob("*.ply")

    for ply_file in search_pattern:
        # Find corresponding CSV file
        csv_file = ply_file.with_suffix('.csv')

        if csv_file.exists():
            relative_dir = ply_file.parent.relative_to(root_path)
            relative_dir_str = str(relative_dir) if str(relative_dir) != "." else "root"
            file_pairs.append((str(ply_file), str(csv_file), relative_dir_str, ply_file.stem))

    return sorted(file_pairs)


def get_output_dir_for_ply(ply_file_path, input_root, output_root, strategy="mirror"):
    """
    Generate output directory based on PLY file path and strategy.

    Args:
        ply_file_path: Full path to the PLY file
        input_root: Input root directory
        output_root: Output root directory
        strategy:
            - "mirror": Mirror input directory structure
            - "flat": Flat output

    Returns:
        Output directory path (created)
    """
    ply_path = Path(ply_file_path)
    input_root_path = Path(input_root)
    output_root_path = Path(output_root)

    try:
        if strategy == "mirror":
            relative_dir = ply_path.parent.relative_to(input_root_path)
            output_dir = output_root_path / relative_dir
        elif strategy == "flat":
            model_name = ply_path.stem
            output_dir = output_root_path / model_name
        else:
            raise ValueError(f"Unknown output strategy: {strategy}")

        os.makedirs(output_dir, exist_ok=True)
        return str(output_dir)

    except Exception as e:
        print(f"Error creating output directory: {e}")
        return None


def print_processing_summary(file_pairs, input_root, output_root, strategy, recursive):
    """Print processing summary information."""
    print(f"\n{'=' * 70}")
    print(f"📊 File Discovery Summary")
    print(f"{'=' * 70}")
    print(f"  Input root directory:         {input_root}")
    print(f"  Output root directory:         {output_root}")
    print(f"  Output strategy:           {strategy} ({'Mirror directory structure' if strategy == 'mirror' else 'Flat output'})")
    print(f"  Search mode:           {'Recursively search all subdirectories' if recursive else 'Search only one level directory'}")
    print(f"  Number of file pairs found:     {len(file_pairs)} pairs")
    print(f"{'=' * 70}\n")

    if file_pairs:
        print("File list to be processed:")
        for i, (ply_path, csv_path, rel_dir, filename) in enumerate(file_pairs, 1):
            print(f"  [{i:2d}] {rel_dir:30s} → {filename} (PLY + CSV)")
        print()
    else:
        print("⚠️  No PLY-CSV file pairs found, program will exit.\n")


# ============================================================================
# Core Processing Functions
# ============================================================================

def color_ply_by_iou(ply_file_path, iou_csv_path, output_ply_path,
                     iou_column_name='IOU',
                     face_index_column_csv='face_idx_ply',
                     colormap_name='turbo',
                     min_iou_for_map=0.0,
                     max_iou_for_map=1.0):
    """
    Color faces in PLY file based on IoU values for color mapping.
    """
    print(f"\n  Start processing PLY file: {os.path.basename(ply_file_path)}")
    print(f"  Using IoU data: {os.path.basename(iou_csv_path)}")

    try:
        plydata_in = PlyData.read(ply_file_path)
        vertices_element = plydata_in['vertex']
        faces_original_element = plydata_in['face']
        faces_original_data = faces_original_element.data

        # Correct way: use plydata_in.text property
        is_text_format = plydata_in.text

        print(f"    ✓ Successfully read PLY: {len(vertices_element.data)} vertices, {len(faces_original_data)} faces.")
        print(f"    ℹ️  PLY file format: {'Text (ASCII)' if is_text_format else 'Binary'}")
        print(f"    ℹ️  Original face attributes: {faces_original_data.dtype.names}")

    except Exception as e:
        print(f"    ❌ Error: Failed to read PLY file: {e}")
        traceback.print_exc()
        return False

    try:
        iou_df = pd.read_csv(iou_csv_path)
        if iou_column_name not in iou_df.columns:
            print(f"    ❌ Error: Column '{iou_column_name}' not found in CSV")
            return False
        if face_index_column_csv not in iou_df.columns:
            print(f"    ❌ Error: Face index column '{face_index_column_csv}' not found")
            return False
        iou_df[face_index_column_csv] = iou_df[face_index_column_csv].astype(int)
        print(f"    ✓ Successfully read CSV: {len(iou_df)} rows of IoU data.")
    except Exception as e:
        print(f"    ❌ Error: Failed to read CSV file: {e}")
        traceback.print_exc()
        return False

    try:
        cmap = plt.get_cmap(colormap_name)
    except ValueError:
        print(f"    ⚠️  Colormap '{colormap_name}' not found, using default 'turbo'.")
        cmap = plt.get_cmap('turbo')

    num_faces = len(faces_original_data)
    iou_map = pd.Series(iou_df[iou_column_name].values, index=iou_df[face_index_column_csv]).to_dict()

    face_data_list_for_numpy = []
    vertex_indices_property_name = 'vertex_indices'

    if vertex_indices_property_name not in faces_original_data.dtype.names:
        print(
            f"    ❌ Error: Attribute '{vertex_indices_property_name}' not found in face data. Available attributes: {faces_original_data.dtype.names}")
        return False

    for i in range(num_faces):
        face_vertex_indices_raw = faces_original_data[i][vertex_indices_property_name]
        if isinstance(face_vertex_indices_raw, np.ndarray):
            face_vertex_indices = face_vertex_indices_raw.tolist()
        else:
            face_vertex_indices = list(face_vertex_indices_raw)

        iou_value = iou_map.get(i, 0.0)
        if pd.isna(iou_value):
            iou_value = 0.0

        denominator = max_iou_for_map - min_iou_for_map
        if abs(denominator) < 1e-9:  # Avoid division by a number very close to zero
            normalized_iou = 0.0 if iou_value <= min_iou_for_map else 1.0
        else:
            normalized_iou = (np.clip(iou_value, min_iou_for_map, max_iou_for_map) - min_iou_for_map) / denominator
        normalized_iou = np.clip(normalized_iou, 0.0, 1.0)

        color_rgba = cmap(normalized_iou)
        red = int(color_rgba[0] * 255)
        green = int(color_rgba[1] * 255)
        blue = int(color_rgba[2] * 255)

        face_data_list_for_numpy.append((face_vertex_indices, red, green, blue))

    try:
        new_face_dtype = np.dtype([('vertex_indices', 'O'),
                                   ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])

        faces_colored_array = np.array(face_data_list_for_numpy, dtype=new_face_dtype)

        faces_colored_element = PlyElement.describe(
            faces_colored_array,
            'face',
            comments=[f'Colored by IoU using {colormap_name}. Original texture info (texcoord, texnumber) removed.']
        )

        # Use plydata_in.text (public property) to determine output format
        plydata_out = PlyData([vertices_element, faces_colored_element], text=plydata_in.text)
        plydata_out.write(output_ply_path)
        print(f"    ✓ Successfully write colored PLY file to: {output_ply_path}")
        print(f"    ℹ️  Note: Output PLY faces contain only color, original texture coordinates have been removed.")
        return True

    except Exception as e:
        print(f"    ❌ Error: Failed to write PLY file: {e}")
        traceback.print_exc()
        return False


# ============================================================================
# Main Program Entry
# ============================================================================

if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("🎨 PLY File IoU Coloring Tool - Automated Version")
    print("=" * 70)

    # ========== Configuration Section ==========

    # Input root directory (folder containing PLY and CSV files)
    INPUT_ROOT_DIR = r"C:\Users\12397\Desktop\SFH\results\IOU"

    # Output root directory
    OUTPUT_ROOT_DIR = r"C:\Users\12397\Desktop\SFH\color"

    # Output directory strategy: "mirror" (mirror directory structure) or "flat" (flat output)
    OUTPUT_STRATEGY = "flat"

    # Whether to recursively search subdirectories
    RECURSIVE_SEARCH = True

    # Colormap options: 'turbo', 'viridis', 'plasma', 'inferno', 'magma', 'cividis',
    #           'Greys', 'Purples', 'Blues', 'Greens', 'Oranges', 'Reds', etc.
    COLORMAP_NAME = 'turbo'

    # IoU display range
    MIN_IOU_DISPLAY = 0.0
    MAX_IOU_DISPLAY = 1.0

    # ========== End of Configuration Section ==========

    os.makedirs(OUTPUT_ROOT_DIR, exist_ok=True)

    # Discover all PLY-CSV file pairs
    file_pairs = discover_ply_and_csv_pairs(INPUT_ROOT_DIR, recursive=RECURSIVE_SEARCH)

    # Print summary
    print_processing_summary(file_pairs, INPUT_ROOT_DIR, OUTPUT_ROOT_DIR, OUTPUT_STRATEGY, RECURSIVE_SEARCH)

    if not file_pairs:
        print("❌ No PLY-CSV file pairs found, program exit.")
        exit(1)

    # Process each file pair
    successful_count = 0
    failed_count = 0

    for file_idx, (ply_path, csv_path, rel_dir, filename) in enumerate(file_pairs, 1):
        print(f"\n[{file_idx}/{len(file_pairs)}] Processing: {rel_dir}/{filename}")
        print("─" * 70)

        # Get output directory for this file
        output_dir = get_output_dir_for_ply(ply_path, INPUT_ROOT_DIR, OUTPUT_ROOT_DIR, OUTPUT_STRATEGY)

        if output_dir is None:
            print(f"  ❌ Cannot create output directory, skipping this file.")
            failed_count += 1
            continue

        output_ply_path = os.path.join(output_dir, f"{filename}.ply")

        # Process file
        success = color_ply_by_iou(
            ply_file_path=ply_path,
            iou_csv_path=csv_path,
            output_ply_path=output_ply_path,
            iou_column_name='IoU',
            face_index_column_csv='face_idx_ply',
            colormap_name=COLORMAP_NAME,
            min_iou_for_map=MIN_IOU_DISPLAY,
            max_iou_for_map=MAX_IOU_DISPLAY
        )

        if success:
            successful_count += 1
        else:
            failed_count += 1

    # Final summary
    print("\n" + "=" * 70)
    print("📋 Processing Completed Summary")
    print("=" * 70)
    print(f"  ✅ Successfully processed: {successful_count} files")
    print(f"  ❌ Failed processing: {failed_count} files")
    print(f"  📊 Total: {len(file_pairs)} file pairs")
    print(f"  📁 Colored files saved in: {OUTPUT_ROOT_DIR}")
    print("=" * 70)

    # Display colormap example
    try:
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'sans-serif']
        plt.rcParams['axes.unicode_minus'] = False

        fig, ax = plt.subplots(figsize=(10, 1.5))
        fig.subplots_adjust(bottom=0.4)
        norm = plt.Normalize(MIN_IOU_DISPLAY, MAX_IOU_DISPLAY)
        cb = fig.colorbar(
            cm.ScalarMappable(norm=norm, cmap=plt.get_cmap(COLORMAP_NAME)),
            cax=ax, orientation='horizontal', label=f'IoU values'
        )

        title = f"IoU Colormap Example for PLY Coloring (Colormap: {COLORMAP_NAME}, Range: {MIN_IOU_DISPLAY:.2f} - {MAX_IOU_DISPLAY:.2f})"
        plt.suptitle(title, y=0.98)

        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"\n⚠️  Error displaying colormap example: {e}")

    print("\n✅ All processing completed!\n")
