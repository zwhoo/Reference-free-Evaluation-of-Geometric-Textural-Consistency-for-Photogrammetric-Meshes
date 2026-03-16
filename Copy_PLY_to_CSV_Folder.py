import os
import shutil


def find_corresponding_ply(csv_file_path, search_root):
    """
    Find the PLY file corresponding to CSV file in the specified root directory.

    Args:
        csv_file_path: Full path to the CSV file
        search_root: Root directory to search for PLY files

    Returns:
        Full path to the found PLY file, or None if not found
    """
    # Extract CSV filename (without extension) as PLY filename base
    csv_filename = os.path.splitext(os.path.basename(csv_file_path))[0]
    target_ply_name = f"{csv_filename}.ply"

    # Recursively search root directory and subdirectories
    for root, _, files in os.walk(search_root):
        for file in files:
            if file == target_ply_name:
                return os.path.join(root, file)
    return None


def copy_ply_to_csv_dir(csv_file_path, ply_file_path):
    """
    Copy PLY file to the directory where CSV file is located.

    Args:
        csv_file_path: Full path to the CSV file
        ply_file_path: Full path to the PLY file

    Returns:
        (Success status, destination PLY file path)
    """
    # Get directory where CSV file is located
    csv_dir = os.path.dirname(csv_file_path)
    # Build destination PLY file path (same directory as CSV)
    dest_ply_path = os.path.join(csv_dir, os.path.basename(ply_file_path))

    try:
        # Copy file (preserving metadata)
        shutil.copy2(ply_file_path, dest_ply_path)
        return True, dest_ply_path
    except Exception as e:
        print(f"   ❌ Copy failed: {e}")
        return False, None


def process_directory(root_dir):
    """
    Process specified root directory: search for all CSV files and copy corresponding PLY files to the same directory.

    Args:
        root_dir: Root directory path (search for CSV and PLY files in this directory)
    """
    # Check if root directory exists
    if not os.path.exists(root_dir):
        print(f"❌ Error: Root directory does not exist: {root_dir}")
        return

    print(f"📁 Start processing root directory: {root_dir}")
    print("=" * 70)

    # 1. Collect all CSV files
    csv_files = []
    for root, _, files in os.walk(root_dir):
        for file in files:
            if file.lower().endswith('.csv'):
                csv_files.append(os.path.join(root, file))

    if not csv_files:
        print("⚠️  No CSV files found, program exit.")
        return

    print(f"📋 Found {len(csv_files)} CSV files, start processing...\n")

    # 2. Process each CSV file
    total_csv = len(csv_files)
    found_ply = 0
    copied_ply = 0
    failed_ply = 0

    for i, csv_path in enumerate(csv_files, 1):
        print(f"[{i}/{total_csv}] Processing: {csv_path}")

        # Find corresponding PLY file (search in the same root directory)
        ply_path = find_corresponding_ply(csv_path, root_dir)
        if not ply_path:
            print("   ⚠️  No corresponding PLY file found")
            failed_ply += 1
        else:
            found_ply += 1
            print(f"   ✅ Found PLY file: {ply_path}")

            # Copy PLY file to CSV directory
            success, dest_path = copy_ply_to_csv_dir(csv_path, ply_path)
            if success:
                copied_ply += 1
                print(f"   📁 Copied to: {dest_path}")
            else:
                failed_ply += 1
        print()

    # 3. Output processing summary
    print("=" * 70)
    print("📊 Processing Summary")
    print("=" * 70)
    print(f"Total CSV files: {total_csv}")
    print(f"Found corresponding PLY files: {found_ply}")
    print(f"Successfully copied PLY files: {copied_ply}")
    print(f"Not found/copy failed: {failed_ply}")
    print("=" * 70)


def main():
    """Main function: execute processing"""
    # Set root directory address directly here
    root_dir = r"C:\Users\12397\Desktop\SFH"
    # Example: root_dir = r"D:\path\to\your\root\directory"
    
    process_directory(root_dir)


if __name__ == "__main__":
    main()