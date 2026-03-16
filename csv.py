import os
import pandas as pd
from scipy.stats import skew, kurtosis
from pathlib import Path


# ============================================================================
# File Discovery Functions
# ============================================================================

def discover_csv_files(root_dir, recursive=True):
    """
    Automatically discover all CSV files in root_dir.

    Args:
        root_dir: Input root directory
        recursive: Whether to recursively search subdirectories

    Returns:
        List, each element is (csv_file_path, relative_dir_path, filename)
    """
    root_path = Path(root_dir)
    if not root_path.exists():
        print(f"Error: Input directory does not exist: {root_dir}")
        return []

    csv_files = []

    if recursive:
        search_pattern = root_path.rglob("*.csv")
    else:
        search_pattern = root_path.glob("*.csv")

    for csv_file in search_pattern:
        relative_dir = csv_file.parent.relative_to(root_path)
        relative_dir_str = str(relative_dir) if str(relative_dir) != "." else "root"
        csv_files.append((str(csv_file), relative_dir_str, csv_file.stem))

    return sorted(csv_files)


def get_output_dir_for_csv(csv_file_path, input_root, output_root, strategy="mirror"):
    """
    Generate output directory based on CSV file path and strategy.

    Args:
        csv_file_path: Full path to the CSV file
        input_root: Input root directory
        output_root: Output root directory
        strategy: "mirror" (mirror structure) or "flat" (flat)

    Returns:
        Output directory path (created)
    """
    csv_path = Path(csv_file_path)
    input_root_path = Path(input_root)
    output_root_path = Path(output_root)

    try:
        if strategy == "mirror":
            relative_dir = csv_path.parent.relative_to(input_root_path)
            output_dir = output_root_path / relative_dir
        elif strategy == "flat":
            filename = csv_path.stem
            output_dir = output_root_path / filename
        else:
            raise ValueError(f"Unknown output strategy: {strategy}")

        os.makedirs(output_dir, exist_ok=True)
        return str(output_dir)

    except Exception as e:
        print(f"Error creating output directory: {e}")
        return None


# ============================================================================
# Statistical Calculation Functions (Keep Original)
# ============================================================================

def compute_statistics(df):
    """Calculate statistics, including area-weighted mean"""
    series = df['IoU']
    area = df['Area_3D']

    basic_stats = {
        'count': series.count(),
        'mean': series.mean(),
        'std': series.std(),
        'min': series.min(),
        '25%': series.quantile(0.25),
        '50%': series.median(),
        '75%': series.quantile(0.75),
        'max': series.max(),
        'skewness': skew(series, nan_policy='omit'),
        'kurtosis': kurtosis(series, nan_policy='omit')
    }

    # Area-weighted mean IoU
    if 'Area_3D' in df.columns and area.sum() > 0:
        weighted_mean = (series * area).sum() / area.sum()
        basic_stats['area_weighted_mean'] = weighted_mean
    else:
        basic_stats['area_weighted_mean'] = float('nan')

    return basic_stats


# ============================================================================
# File Processing Functions
# ============================================================================

def process_file(input_csv_path, output_dir, identifier):
    """
    Process a single CSV file.

    Args:
        input_csv_path: Full path to the input CSV file
        output_dir: Output directory
        identifier: Identifier for statistical results (Level name or filename)

    Returns:
        (stats dictionary, modified row count, input path, output path)
    """
    output_filename = os.path.splitext(os.path.basename(input_csv_path))[0]
    output_path = os.path.join(output_dir, f"{output_filename}.csv")

    df = pd.read_csv(input_csv_path)

    # Convert to numeric type
    df['Es_px'] = pd.to_numeric(df['Es_px'], errors='coerce')
    df['IoU'] = pd.to_numeric(df['IoU'], errors='coerce')
    df['Area_3D'] = pd.to_numeric(df['Area_3D'], errors='coerce')

    # Set IoU to 1 for conditional rows
    mask = df['Es_px'] == 0
    modified_count = mask.sum()
    df.loc[mask, 'IoU'] = 1.0

    # Control IoU not exceeding 1
    df.loc[df['IoU'] > 1.0, 'IoU'] = 1.0

    # Save modified CSV
    df.to_csv(output_path, index=False, encoding='utf-8-sig')

    # Statistical calculation
    stats = compute_statistics(df)

    return stats, modified_count, input_csv_path, output_path


# ============================================================================
# Main Program Entry
# ============================================================================

if __name__ == '__main__':

    # ========== Configuration Section ==========

    # Input root directory
    RESULTS_ROOT_DIR = r"C:\Users\12397\Desktop\SFH\results"

    # Output root directory
    OUTPUT_BASE_DIR = r"C:\Users\12397\Desktop\SFH\results\IOU"

    # Output strategy: "mirror" (mirror directory structure) or "flat" (flat)
    OUTPUT_STRATEGY = "mirror"

    # Whether to recursively search subdirectories
    RECURSIVE_SEARCH = True

    # ========== End of Configuration Section ==========

    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

    print(f"--- Start processing CSV files, output to: {OUTPUT_BASE_DIR} ---\n")

    # Discover all CSV files
    csv_files = discover_csv_files(RESULTS_ROOT_DIR, recursive=RECURSIVE_SEARCH)

    if not csv_files:
        print("No CSV files found, program exit.")
        exit(1)

    all_stats = []

    # Process each discovered CSV file
    for csv_path, rel_dir, filename in csv_files:
        # Get output directory
        output_dir = get_output_dir_for_csv(csv_path, RESULTS_ROOT_DIR, OUTPUT_BASE_DIR, OUTPUT_STRATEGY)

        if output_dir is None:
            continue

        try:
            # Use filename as identifier
            stats, modified_count, in_path, out_path = process_file(csv_path, output_dir, filename)
            all_stats.append({filename: filename, **stats})

            print(f"Processing: {in_path}")
            print(f"   Modified: {modified_count} rows of IoU set to 1.0")
            print(f"   Saved modified CSV to: {out_path}\n")

        except Exception as e:
            print(f"Processing failed: {csv_path}")
            print(f"   Error: {e}\n")

    print("--- All files processed ---\n")

    # Save statistics as a single CSV file
    if all_stats:
        stats_df = pd.DataFrame(all_stats)

        # Reorder columns
        first_col = list(stats_df.columns)[0]  # Get first column (filename column)
        cols = [
            first_col, 'count', 'mean', 'area_weighted_mean', 'std',
            'min', '25%', '50%', '75%', 'max', 'skewness', 'kurtosis'
        ]
        stats_df = stats_df[cols]

        stats_output_path = os.path.join(OUTPUT_BASE_DIR, "Statistics.csv")
        stats_df.to_csv(stats_output_path, index=False, encoding='utf-8-sig')

        print(f"=== Statistics saved to: {stats_output_path} ===")
